# retrieval.py
import hashlib
import re
from difflib import SequenceMatcher

def extract_unique_sentences(docs):
    """Parses documents to extract and deduplicate sentences by section."""
    seen = set()
    section_pattern = re.compile(r'^(EXPERIENCE|EDUCATION|PROJECTS?|SKILLS?|ACHIEVEMENTS?|CERTIFICATIONS?|OBJECTIVE|SUMMARY|CONTACT|SOCIAL SERVICE|EXTRA-CURRICULAR ACTIVITIES|PROFESSIONAL EXPERIENCE)\b', re.IGNORECASE)
    placeholder_patterns = [
        re.compile(r'lorem ipsum', re.IGNORECASE),
        re.compile(r'company, location', re.IGNORECASE),
        re.compile(r'job title', re.IGNORECASE),
        re.compile(r'month 20xx', re.IGNORECASE),
        re.compile(r'n/a', re.IGNORECASE),
        re.compile(r'no relevant docs', re.IGNORECASE),
        re.compile(r'not provided', re.IGNORECASE),
        re.compile(r'no information', re.IGNORECASE),
        re.compile(r'♂phone', re.IGNORECASE),
        re.compile(r'/envel⌢pe', re.IGNORECASE),
        re.compile(r'/github', re.IGNORECASE),
        re.compile(r'/linkedin', re.IGNORECASE),
        re.compile(r'\+91\s*\d{10}', re.IGNORECASE),  # Phone numbers
        re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', re.IGNORECASE),  # Emails
        re.compile(r'https?://[^\s]+', re.IGNORECASE),  # URLs
        re.compile(r'^\d{4}\s*-\s*\w+\s*\d{4}$', re.IGNORECASE),  # Date ranges
        re.compile(r'^\w+\s+\d{4}\s*-\s*\w+\s*\d{4}$', re.IGNORECASE),
    ]
    sections = {}
    current_section = None
    
    def is_similar_to_existing(text, existing_texts, threshold=0.8):
        text_lower = text.lower()
        for existing in existing_texts:
            existing_lower = existing.lower()
            similarity = SequenceMatcher(None, text_lower, existing_lower).ratio()
            if similarity > threshold:
                return True
            text_words = set(text_lower.split())
            existing_words = set(existing_lower.split())
            if len(text_words) > 3 and len(existing_words) > 3:
                overlap = len(text_words.intersection(existing_words))
                if overlap > min(len(text_words), len(existing_words)) * 0.7:
                    return True
        return False
    
    all_texts = []
    for doc in docs:
        lines = doc.page_content.splitlines()
        for line in lines:
            clean = line.strip()
            if len(clean) < 8:
                continue
            if any(pat.search(clean) for pat in placeholder_patterns):
                continue
            match = section_pattern.match(clean)
            if match:
                current_section = match.group(1).upper()
                if current_section not in sections:
                    sections[current_section] = []
                continue
            if clean not in seen and not is_similar_to_existing(clean, all_texts):
                if current_section:
                    sections.setdefault(current_section, []).append(clean)
                else:
                    sections.setdefault('GENERAL', []).append(clean)
                seen.add(clean)
                all_texts.append(clean)
    return sections

def retrieve_and_deduplicate_docs(vectorstore, query, retrieval_count=8, search_strategy="mmr", confidence_threshold=0.5, max_context_length=6000):
    """Query the vector database using multiple strategies and merge the results without duplicates."""
    all_docs = []
    enhanced_retrieval_count = max(retrieval_count * 2, 12)
    
    # 1. MMR strategy
    try:
        mmr_retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": enhanced_retrieval_count, "fetch_k": enhanced_retrieval_count * 3, "lambda_mult": 0.7}
        )
        mmr_docs = mmr_retriever.invoke(query)
        all_docs.extend(mmr_docs)
    except Exception as e:
        print(f"MMR retrieval failed: {e}")
        
    # 2. Similarity search
    try:
        similarity_retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": enhanced_retrieval_count}
        )
        similarity_docs = similarity_retriever.invoke(query)
        all_docs.extend(similarity_docs)
    except Exception as e:
        print(f"Similarity retrieval failed: {e}")
        
    # 3. Threshold search
    try:
        threshold_retriever = vectorstore.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"k": enhanced_retrieval_count, "score_threshold": 0.1}
        )
        threshold_docs = threshold_retriever.invoke(query)
        all_docs.extend(threshold_docs)
    except Exception as e:
        print(f"Threshold retrieval failed: {e}")
        
    # 4. Broad search
    try:
        broad_retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 20}
        )
        broad_docs = broad_retriever.invoke(query)
        all_docs.extend(broad_docs)
    except Exception as e:
        print(f"Broad search failed: {e}")
        
    # Fallback
    if not all_docs:
        try:
            basic_retriever = vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 20}
            )
            all_docs = basic_retriever.invoke(query)
        except Exception as e:
            print(f"Basic similarity failed: {e}")
            return []
            
    # Deduplicate chunks at chunk-level (preserving distinct chunks from the same file)
    seen_ids = set()
    unique_docs = []
    for doc in all_docs:
        meta = doc.metadata if hasattr(doc, 'metadata') and isinstance(doc.metadata, dict) else {}
        file_key = meta.get('file_id', meta.get('id', meta.get('file_name', 'unknown')))
        if 'chunk_id' in meta:
            chunk_key = (file_key, meta['chunk_id'])
        else:
            content_hash = hashlib.sha256(doc.page_content.encode('utf-8')).hexdigest()[:16]
            chunk_key = (file_key, content_hash)
        if chunk_key not in seen_ids:
            seen_ids.add(chunk_key)
            unique_docs.append(doc)
            
    final_docs = unique_docs
    if not final_docs:
        return []
        
    # Limit context length
    total_chars = 0
    final_docs_limited = []
    for doc in final_docs:
        doc_length = len(doc.page_content)
        if total_chars + doc_length <= max_context_length * 2:
            final_docs_limited.append(doc)
            total_chars += doc_length
        else:
            break
            
    final_docs = final_docs_limited
    
    # Filter based on name/keywords mentioned in query
    potential_names = re.findall(r'\b[A-Z][a-z]+\b', query)
    exclude_words = {
        'tell', 'me', 'about', 'what', 'who', 'where', 'when', 'how', 'why',
        'give', 'show', 'find', 'list', 'search', 'get', 'details', 'information', 
        'info', 'resume', 'resumes', 'cv', 'cvs', 'profile', 'profiles', 
        'document', 'documents', 'file', 'files', 'data', 'detail', 'share', 
        'send', 'print', 'please', 'would', 'could', 'should', 'with', 'from', 
        'this', 'that', 'them', 'their', 'they', 'have', 'were', 'been', 'some', 
        'more', 'only', 'than', 'first', 'last', 'next', 'candidate', 'candidates', 
        'person', 'people', 'user', 'users', 'and', 'or', 'for', 'the', 'in', 'on', 'at'
    }
    lowercase_words = [
        word for word in query.lower().split() 
        if len(word) > 3 and word not in exclude_words
    ]
    seen_names = set()
    unique_names = []
    for name in (potential_names + lowercase_words):
        name_lower = name.lower()
        if name_lower not in seen_names:
            seen_names.add(name_lower)
            unique_names.append(name_lower)
    potential_names = unique_names
    
    relevant_docs = []
    if potential_names:
        for doc in final_docs:
            doc_content_lower = doc.page_content.lower()
            doc_title_lower = doc.metadata.get('title', '').lower()
            matched_names = [name for name in potential_names if name in doc_content_lower or name in doc_title_lower]
            if matched_names:
                relevant_docs.append(doc)
    else:
        query_words = set(query.lower().split())
        for doc in final_docs:
            doc_content_lower = doc.page_content.lower()
            doc_words = set(doc_content_lower.split())
            if len(query_words.intersection(doc_words)) > 0:
                relevant_docs.append(doc)
                
    return relevant_docs if relevant_docs else final_docs
