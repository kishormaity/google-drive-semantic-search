# vector_store.py
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from config import BACKEND_DIR

def load_or_create_vectorstore(documents=None, user_id="default", use_existing=False, chunk_size=800, chunk_overlap=300):
    index_path = os.path.join(BACKEND_DIR, "user_data", user_id, "faiss_index")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    if use_existing and os.path.exists(os.path.join(index_path, "index.faiss")):
        print("Loading existing FAISS index...")
        return FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)

    if documents is None:
        raise ValueError("No documents provided and use_existing=False")

    print(f"Creating new FAISS index from documents with chunk_size={chunk_size}, chunk_overlap={chunk_overlap}...")
    
    # Enhanced text splitter with better parameters
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""]  # Better separators
    )
    
    texts = text_splitter.split_documents(documents)
    
    # Add chunk metadata for better retrieval
    for i, text in enumerate(texts):
        if hasattr(text, 'metadata'):
            text.metadata['chunk_id'] = i
            text.metadata['chunk_size'] = len(text.page_content)
            if 'file_name' not in text.metadata:
                text.metadata['file_name'] = text.metadata.get('source', 'Unknown')
    
    print(f"Created {len(texts)} text chunks")
    
    vectorstore = FAISS.from_documents(texts, embeddings)
    vectorstore.save_local(index_path)

    return vectorstore

def build_faiss_index(documents, embeddings, index_dir):
    print("Splitting documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(documents)
    print(f"Total chunks: {len(chunks)}")

    print("Creating FAISS vectorstore...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    os.makedirs(index_dir, exist_ok=True)
    vectorstore.save_local(index_dir)
    print(f"FAISS index saved at: {index_dir}")
    return vectorstore
