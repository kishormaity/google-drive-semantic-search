# query_engine.py
import json
import os
import time
import requests
from langchain_google_genai import ChatGoogleGenerativeAI
from retrieval import retrieve_and_deduplicate_docs
from prompt_builder import build_prompt_with_context, generate_sources_and_validation

_PROVIDER_COOLDOWN_UNTIL = {}


def _is_in_cooldown(provider: str) -> bool:
    return time.monotonic() < _PROVIDER_COOLDOWN_UNTIL.get(provider, 0.0)


def _set_cooldown(provider: str, seconds: float = None) -> None:
    cd = seconds if seconds is not None else float(os.getenv("LLM_COOLDOWN_SECONDS", "60"))
    _PROVIDER_COOLDOWN_UNTIL[provider] = time.monotonic() + cd


def stream_llm_groq(prompt: str, model: str = None, temperature: float = 0.1, timeout_s: float = 20.0):
    """Native SSE streaming for Groq OpenAI-compatible chat completions."""
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY environment variable is not set.")
    groq_api_key = groq_api_key.strip().strip("'\"")
    headers = {"Authorization": f"Bearer {groq_api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model or os.getenv("PRIMARY_LLM_MODEL", "openai/gpt-oss-20b"),
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "stream": True,
    }
    with requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=timeout_s,
        stream=True,
    ) as resp:
        if resp.status_code != 200:
            raise Exception(f"Groq API error (status code {resp.status_code}): {resp.text}")
        resp.encoding = "utf-8"
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line or not raw_line.startswith("data: "):
                continue
            data_str = raw_line[6:].strip()
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
            delta = chunk.get("choices", [{}])[0].get("delta", {})
            content = delta.get("content")
            if content:
                yield content

def query_llm_groq(prompt: str, temperature: float = 0.01) -> str:
    """Helper to query Groq API as a fallback when Gemini is unavailable."""
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        print("Fallback Debug: GROQ_API_KEY is missing or empty.")
        raise ValueError("GROQ_API_KEY environment variable is not set.")
    
    groq_api_key = groq_api_key.strip().strip("'\"")
    print(f"Fallback Debug: Attempting Groq query (API key length: {len(groq_api_key)})")
    
    headers = {
        "Authorization": f"Bearer {groq_api_key}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": os.getenv("FALLBACK_LLM_MODEL", "openai/gpt-oss-20b"),  # Supported fast fallback model
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature
    }
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=10
        )
        print(f"Fallback Debug: Groq API response code: {response.status_code}")
        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]
        else:
            raise Exception(f"Groq API error (status code {response.status_code}): {response.text}")
    except Exception as http_err:
        print(f"Fallback Debug: HTTP request to Groq failed: {http_err}")
        raise http_err

def query_llm(vectorstore, query, evaluate_response=True, retrieval_count=8, model="gemini-3.5-flash", temperature=0.01, search_strategy="mmr", confidence_threshold=0.5, prompt_template="default", max_context_length=6000, retrieval_mode="hybrid_rrf_rerank", filters=None):
    """Executes the standard RAG pipeline to answer the user query."""
    print(f"\nNew query received: {query}")
    print(f"Using model: {model}, retrieval_count: {retrieval_count}, temperature: {temperature}, search_strategy: {search_strategy}, retrieval_mode: {retrieval_mode}")
    
    from retrieval_pipeline import run_retrieval_pipeline
    final_docs, _trace = run_retrieval_pipeline(
        vectorstore=vectorstore,
        query=query,
        mode=retrieval_mode,
        filters=filters,
        final_k=retrieval_count,
        max_context_length=max_context_length,
    )
    
    if not final_docs:
        return "No relevant documents found for your question. Please check if the information exists in your documents."
        
    formatted_prompt = build_prompt_with_context(final_docs, query)
    
    if "claude" in model.lower() or "gemini-1.5" in model.lower():
        model = "gemini-3.5-flash"
        
    response_text = None
    try:
        llm = ChatGoogleGenerativeAI(
            model=model,
            google_api_key=os.getenv("GEMINI_API_KEY"),
            temperature=temperature
        )
        response = llm.invoke(formatted_prompt)
        response_text = response.content
        if isinstance(response_text, list):
            response_text = "".join([part.get("text", "") if isinstance(part, dict) else str(part) for part in response_text])
        print("Gemini answered successfully.")
    except Exception as gemini_err:
        print(f"Gemini query failed: {gemini_err}. Attempting fallback to Groq...")
        groq_api_key = os.getenv("GROQ_API_KEY")
        if groq_api_key:
            try:
                response_text = query_llm_groq(formatted_prompt, temperature)
                print("Groq fallback answered successfully.")
            except Exception as groq_err:
                print(f"Groq fallback failed: {groq_err}")
                raise gemini_err
        else:
            print("No GROQ_API_KEY available for fallback.")
            raise gemini_err
            
    response = generate_sources_and_validation(final_docs, response_text)
    
    if evaluate_response:
        try:
            from evaluator import evaluate_qa_response
            evaluation = evaluate_qa_response(query, response_text)
            
            eval_info = f"\n\nResponse Quality:\n"
            eval_info += f"• Relevance: {evaluation.get('relevance_score', 'N/A')}/5\n"
            eval_info += f"• Completeness: {evaluation.get('completeness_score', 'N/A')}/5\n"
            eval_info += f"• Overall Score: {evaluation.get('overall_score', 'N/A')}/5"
            
            response += eval_info
            print(f"Response evaluated - Score: {evaluation.get('overall_score', 'N/A')}")
        except Exception as e:
            print(f"Evaluation failed: {e}")
            response += "\n\nEvaluation failed"
            
    return response

def query_llm_stream(vectorstore, query, evaluate_response=True, retrieval_count=8, model="gemini-3.5-flash", temperature=0.01, search_strategy="mmr", confidence_threshold=0.5, prompt_template="default", max_context_length=6000, retrieval_mode="hybrid_rrf_rerank", filters=None):        
    """Streaming version of query_llm that yields tokens sequentially."""
    print(f"\nNew streaming query received: {query}")
    print(f"Using model: {model}, retrieval_count: {retrieval_count}, temperature: {temperature}, search_strategy: {search_strategy}, retrieval_mode: {retrieval_mode}")
    
    from retrieval_pipeline import run_retrieval_pipeline
    final_docs, _trace = run_retrieval_pipeline(
        vectorstore=vectorstore,
        query=query,
        mode=retrieval_mode,
        filters=filters,
        final_k=retrieval_count,
        max_context_length=max_context_length,
    )
    
    if not final_docs:
        yield "No relevant documents found for your question. Please check if the information exists in your documents."
        return
        
    formatted_prompt = build_prompt_with_context(final_docs, query)
    
    if "claude" in model.lower() or "gemini-1.5" in model.lower():
        model = "gemini-3.5-flash"
        
    response_text = None
    try:
        llm = ChatGoogleGenerativeAI(
            model=model,
            google_api_key=os.getenv("GEMINI_API_KEY"),
            temperature=temperature
        )
        response = llm.invoke(formatted_prompt)
        response_text = response.content
        if isinstance(response_text, list):
            response_text = "".join([part.get("text", "") if isinstance(part, dict) else str(part) for part in response_text])
        print("Gemini answered successfully.")
    except Exception as gemini_err:
        print(f"Gemini query failed: {gemini_err}. Attempting fallback to Groq...")
        groq_api_key = os.getenv("GROQ_API_KEY")
        if groq_api_key:
            try:
                response_text = query_llm_groq(formatted_prompt, temperature)
                print("Groq fallback answered successfully.")
            except Exception as groq_err:
                print(f"Groq fallback failed: {groq_err}")
                raise gemini_err
        else:
            print("No GROQ_API_KEY available for fallback.")
            raise gemini_err
            
    response = generate_sources_and_validation(final_docs, response_text)
    
    if evaluate_response:
        try:
            from evaluator import evaluate_qa_response
            evaluation = evaluate_qa_response(query, response_text)
            
            eval_info = f"\n\nResponse Quality:\n"
            eval_info += f"• Relevance: {evaluation.get('relevance_score', 'N/A')}/5\n"
            eval_info += f"• Completeness: {evaluation.get('completeness_score', 'N/A')}/5\n"
            eval_info += f"• Overall Score: {evaluation.get('overall_score', 'N/A')}/5"
            
            response += eval_info
            print(f"Response evaluated - Score: {evaluation.get('overall_score', 'N/A')}")
        except Exception as e:
            print(f"Evaluation failed: {e}")
            response += "\n\nEvaluation failed"
            
    for i in range(len(response)):
        yield response[:i+1]


def query_llm_native_stream(
    vectorstore,
    query: str,
    retrieval_count: int = 8,
    model: str = None,
    temperature: float = None,
    retrieval_mode: str = "hybrid_rrf_rerank",
    filters: dict = None,
    max_context_tokens: int = 3000,
    conversation_history: list = None,
):
    """
    Phase E native streaming RAG pipeline yielding structured events:
    sources, token, validation, error, done.
    """
    from context_builder import assess_evidence_sufficiency, build_context_and_registry, validate_citations
    from prompt_builder import build_grounded_prompt
    from retrieval_pipeline import run_retrieval_pipeline

    primary_provider = os.getenv("PRIMARY_LLM_PROVIDER", "groq").lower()
    fallback_provider = os.getenv("FALLBACK_LLM_PROVIDER", "gemini").lower()
    primary_model = os.getenv("PRIMARY_LLM_MODEL", "openai/gpt-oss-20b")
    fallback_model = model or os.getenv("FALLBACK_LLM_MODEL", "gemini-3.5-flash")
    if "claude" in fallback_model.lower() or "gemini-1.5" in fallback_model.lower():
        fallback_model = "gemini-3.5-flash"
    temp = temperature if temperature is not None else float(os.getenv("LLM_TEMPERATURE", "0.1"))
    timeout_s = float(os.getenv("LLM_TIMEOUT_SECONDS", "20"))
    max_retries = int(os.getenv("LLM_MAX_RETRIES", "0"))

    if retrieval_mode == "adaptive":
        from adaptive_pipeline import run_adaptive_rag
        docs, trace = run_adaptive_rag(
            vectorstore=vectorstore,
            query=query,
            conversation_history=conversation_history,
            explicit_filters=filters,
            final_k=retrieval_count,
        )
    else:
        docs, trace = run_retrieval_pipeline(
            vectorstore=vectorstore,
            query=query,
            mode=retrieval_mode,
            filters=filters,
            final_k=retrieval_count,
        )
    registry, ctx_stats = build_context_and_registry(docs, max_context_tokens=max_context_tokens)
    sufficient, reason = assess_evidence_sufficiency(registry)

    yield {"event": "sources", "sources": registry, "trace": {**trace, **ctx_stats, "sufficiency": reason}}

    if not sufficient:
        abstention = "I could not find sufficient information in the indexed documents to answer this question."
        yield {"event": "token", "text": abstention}
        yield {"event": "validation", "validation": validate_citations(abstention, registry)}
        yield {"event": "done"}
        return

    effective_query = trace.get("rewritten_query") or query
    prompt = build_grounded_prompt(registry, effective_query)
    emitted_any = False
    accumulated = []

    def _stream_provider(prov: str, mdl: str):
        if prov == "groq":
            yield from stream_llm_groq(prompt, model=mdl, temperature=temp, timeout_s=timeout_s)
        else:
            llm = ChatGoogleGenerativeAI(
                model=mdl,
                google_api_key=os.getenv("GEMINI_API_KEY"),
                temperature=temp,
                timeout=timeout_s,
                max_retries=max_retries,
            )
            for chunk in llm.stream(prompt):
                text = chunk.content if hasattr(chunk, "content") else str(chunk)
                if isinstance(text, list):
                    text = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in text)
                if text:
                    yield text

    providers_to_try = []
    if not _is_in_cooldown(primary_provider):
        providers_to_try.append((primary_provider, primary_model))
    if fallback_provider and fallback_provider != primary_provider and not _is_in_cooldown(fallback_provider):
        providers_to_try.append((fallback_provider, fallback_model))
    if not providers_to_try:
        providers_to_try.append((primary_provider, primary_model))

    last_err = None
    for idx, (prov, mdl) in enumerate(providers_to_try):
        try:
            for text in _stream_provider(prov, mdl):
                emitted_any = True
                accumulated.append(text)
                yield {"event": "token", "text": text}
            last_err = None
            break
        except Exception as err:
            last_err = err
            _set_cooldown(prov)
            if emitted_any:
                yield {"event": "error", "error": "Generation interrupted mid-stream."}
                yield {"event": "done"}
                return
            if idx == len(providers_to_try) - 1:
                yield {"event": "error", "error": f"LLM provider error: {type(err).__name__}"}
                yield {"event": "done"}
                return

    full_text = "".join(accumulated)
    yield {"event": "validation", "validation": validate_citations(full_text, registry)}
    yield {"event": "done"}
