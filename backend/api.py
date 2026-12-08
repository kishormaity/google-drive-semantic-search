# api.py
import hmac
import hashlib
import html
import os
import json
import uuid
import time
import base64
import requests
from datetime import datetime
from typing import Dict, List, Optional
from fastapi import FastAPI, HTTPException, Body, Header, Request
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Import core semantic search functions
from main import load_documents, load_or_create_vectorstore, query_llm_stream, default_config
from auth import auth_servers, get_free_port, run_background_auth_server, get_user_profile
from config import BACKEND_DIR

app = FastAPI(title="Google Drive Semantic Search API")

# Add CORS Middleware to support requests from Next.js (port 3000)
_cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session store (mapping user_id to loaded vectorstore)
sessions = {}

class LoginRequest(BaseModel):
    email: str
    tx_id: Optional[str] = None

class ChatRequest(BaseModel):
    email: str
    query: str
    conversation_id: str
    config_overrides: Optional[dict] = None

class RenameRequest(BaseModel):
    title: str

def _sign_session_token(email: str, mode: str = "personal", sub: Optional[str] = None, ttl_seconds: int = 86400) -> str:
    """Issues an HMAC-SHA256 signed session token bound to verified user identity, mode, and expiration."""
    secret = os.getenv("SESSION_SECRET", "local-dev-secret-change-in-prod").encode("utf-8")
    payload = {
        "uid": email,
        "mode": mode,
        "exp": int(time.time()) + ttl_seconds,
    }
    if sub:
        payload["sub"] = sub
    payload_b64 = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")).decode("ascii")
    sig = hmac.new(secret, payload_b64.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload_b64}.{sig}"


def _verify_signed_token(token: str) -> dict:
    """Verifies HMAC signature and expiration of a session token."""
    secret = os.getenv("SESSION_SECRET", "local-dev-secret-change-in-prod").encode("utf-8")
    if "." not in token:
        raise HTTPException(status_code=401, detail="Invalid session token format.")
    payload_b64, sig = token.rsplit(".", 1)
    expected_sig = hmac.new(secret, payload_b64.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        raise HTTPException(status_code=403, detail="Forbidden: invalid session token signature.")
    try:
        payload = json.loads(base64.urlsafe_b64decode(payload_b64.encode("ascii")).decode("utf-8"))
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid session token payload.")
    if int(payload.get("exp", 0)) < int(time.time()):
        raise HTTPException(status_code=401, detail="Session token expired.")
    return payload


def verify_session_access(email: str, authorization: Optional[str] = None) -> str:
    """Enforces HMAC session token ownership. Personal mode always fails closed."""
    cleaned = validate_safe_id(email, "email")
    app_mode = os.getenv("APP_MODE", "personal").lower()
    if app_mode == "personal":
        enforce = True
    else:
        enforce = os.getenv("ENFORCE_AUTH", "false").lower() == "true"
    if not enforce and not authorization:
        return cleaned
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization header.")
    token = authorization.split(" ", 1)[1].strip()
    payload = _verify_signed_token(token)
    token_uid = payload.get("uid", "")
    if not hmac.compare_digest(token_uid, cleaned):
        raise HTTPException(status_code=403, detail="Forbidden: session token does not match user.")
    app_mode = os.getenv("APP_MODE", "personal").lower()
    token_mode = payload.get("mode", "personal")
    if token_mode != app_mode:
        raise HTTPException(status_code=403, detail="Forbidden: session token mode mismatch.")
    return cleaned


def validate_safe_id(value: str, field_name: str = "identifier") -> str:
    """Rejects empty values or path traversal characters in user/conversation IDs."""
    cleaned = (value or "").strip()
    if not cleaned or ".." in cleaned or "/" in cleaned or "\\" in cleaned or "\x00" in cleaned or ":" in cleaned:
        raise HTTPException(status_code=400, detail=f"Invalid {field_name}.")
    return cleaned

def get_user_vectorstore(user_id: str):
    """Retrieves or loads the vectorstore for a user session (or isolated demo index in APP_MODE=demo)."""
    if os.getenv("APP_MODE", "personal").lower() == "demo":
        if "demo" not in sessions:
            emb_provider = os.getenv("EMBEDDING_PROVIDER", "local").strip().lower()
            default_demo_dir = "c3_gemini_768" if emb_provider == "gemini" else "c3_structure_enriched"
            demo_idx = os.getenv("DEMO_INDEX_PATH") or os.path.join(BACKEND_DIR, "artifacts", "evaluation", "indexes", default_demo_dir)
            if not os.path.exists(os.path.join(demo_idx, "index.faiss")):
                raise HTTPException(status_code=503, detail="Demo index not initialized.")
            from langchain_community.vectorstores import FAISS
            from embeddings_provider import get_embeddings
            emb = get_embeddings()
            vs = FAISS.load_local(demo_idx, emb, allow_dangerous_deserialization=True)
            sessions["demo"] = {"vectorstore": vs, "status": "ready", "config": default_config.copy()}
        return sessions["demo"]["vectorstore"]

    user_id = validate_safe_id(user_id, "user_id")
    if user_id in sessions:
        if sessions[user_id].get("status") == "indexing":
            raise HTTPException(
                status_code=425,
                detail="Vectorstore is currently initializing. Please try again in a few moments."
            )
        return sessions[user_id]["vectorstore"]
    
    # Check if existing FAISS index is on disk
    index_path = os.path.join(BACKEND_DIR, "user_data", user_id, "faiss_index")
    if os.path.exists(os.path.join(index_path, "index.faiss")):
        print(f"FAISS index found for {user_id}. Loading...")
        vectorstore = load_or_create_vectorstore(documents=None, user_id=user_id, use_existing=True)
        sessions[user_id] = {
            "vectorstore": vectorstore,
            "status": "ready",
            "config": default_config.copy()
        }
        return vectorstore
    else:
        raise HTTPException(
            status_code=400, 
            detail="Vectorstore not initialized. Please call /api/login first."
        )

def get_conversations_dir(user_id: str) -> str:
    """Helper to get and create the user's conversations folder."""
    user_id = validate_safe_id(user_id, "user_id")
    conv_dir = os.path.join(BACKEND_DIR, "user_data", user_id, "conversations")
    os.makedirs(conv_dir, exist_ok=True)
    return conv_dir

def save_conversation(user_id: str, conv: dict):
    """Saves a conversation dict to a JSON file."""
    conv_dir = get_conversations_dir(user_id)
    file_path = os.path.join(conv_dir, f"{conv['id']}.json")
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(conv, f, indent=2, default=str)

def load_conversation_file(user_id: str, conv_id: str) -> dict:
    """Loads a single conversation from disk."""
    conv_id = validate_safe_id(conv_id, "conversation_id")
    file_path = os.path.join(get_conversations_dir(user_id), f"{conv_id}.json")
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

# === API ENDPOINTS ===

@app.post("/api/login")
def login(req: LoginRequest, authorization: Optional[str] = Header(default=None)):
    if os.getenv("APP_MODE", "personal").lower() == "demo":
        demo_session_id = f"demo_{uuid.uuid4().hex[:12]}"
        get_user_vectorstore(demo_session_id)
        return {
            "success": True,
            "email": demo_session_id,
            "display_email": "demo@example.com",
            "isNew": False,
            "name": "Demo User",
            "app_mode": "demo",
            "session_token": _sign_session_token(demo_session_id, mode="demo"),
        }

    user_id = validate_safe_id(req.email, "email")
    print(f"[API_LOGIN] Received login request for user_id: {user_id}")

    # Verify either an existing valid session token OR a completed, unclaimed OAuth transaction
    verified_via_token = False
    if authorization and authorization.startswith("Bearer "):
        try:
            verify_session_access(user_id, authorization)
            verified_via_token = True
        except HTTPException:
            verified_via_token = False

    claimed_tx = None
    if not verified_via_token and req.tx_id:
        for tx_key, tx_val in list(auth_servers.items()):
            if tx_val.get("tx_id") == req.tx_id:
                if tx_val.get("claimed"):
                    raise HTTPException(status_code=403, detail="OAuth transaction already claimed.")
                if tx_val.get("status") != "authenticated":
                    raise HTTPException(status_code=401, detail="OAuth transaction is not authenticated.")
                if time.time() > tx_val.get("expires_at", 0):
                    raise HTTPException(status_code=401, detail="OAuth transaction expired.")
                tx_email = tx_val.get("real_email") or tx_key
                if tx_email != user_id and tx_key != user_id:
                    raise HTTPException(status_code=403, detail="OAuth transaction does not match user.")
                tx_val["claimed"] = True
                claimed_tx = (tx_key, tx_val)
                user_id = tx_email
                break
        if claimed_tx is None:
            raise HTTPException(status_code=401, detail="Invalid or unknown OAuth transaction.")

    if not verified_via_token and claimed_tx is None:
        # Unauthenticated login attempt: initiate or reuse a pending OAuth transaction
        existing_tx = auth_servers.get(user_id)
        if existing_tx and existing_tx.get("status") == "pending" and time.time() < existing_tx.get("expires_at", 0):
            tx = existing_tx
        else:
            oauth_redirect = os.getenv("OAUTH_REDIRECT_URI", "").strip()
            login_hint_val = user_id if "@" in user_id else None
            if oauth_redirect:
                from auth import create_hosted_auth_transaction
                tx = create_hosted_auth_transaction(user_id, oauth_redirect, login_hint=login_hint_val)
            else:
                port = get_free_port()
                tx = run_background_auth_server(user_id, port, login_hint=login_hint_val)
        return {
            "success": False,
            "requires_auth": True,
            "auth_url": tx["auth_url"],
            "tx_id": tx["tx_id"],
            "email": user_id,
        }

    try:
        from main import authenticate_drive
        creds = authenticate_drive(user_id, run_server=False)
        profile = get_user_profile(creds)
        real_email = profile.get("email", user_id)

        if real_email in sessions and sessions[real_email].get("status") == "indexing":
            return {
                "success": False,
                "status": "indexing",
                "email": real_email,
                "requires_auth": False
            }

        index_path = os.path.join(BACKEND_DIR, "user_data", real_email, "faiss_index")
        is_new = not os.path.exists(os.path.join(index_path, "index.faiss"))
        emb_provider = os.getenv("EMBEDDING_PROVIDER", "local").strip().lower()
        requires_browser_sync = False

        if emb_provider == "browser" and not is_new:
            from ingest_manager import BROWSER_EMBEDDING_FINGERPRINT
            from sync_manager import load_manifest
            manifest = load_manifest(os.path.join(index_path, "index_manifest.json"))
            if not manifest or manifest.get("browser_fingerprint") != BROWSER_EMBEDDING_FINGERPRINT:
                is_new = True

        if real_email not in sessions or sessions[real_email].get("status") != "ready" or (emb_provider == "browser" and is_new):
            if not is_new:
                vectorstore = load_or_create_vectorstore(documents=None, user_id=real_email, use_existing=True)
                sessions[real_email] = {
                    "vectorstore": vectorstore,
                    "status": "ready",
                    "config": default_config.copy()
                }
            elif emb_provider == "browser":
                requires_browser_sync = True
                sessions[real_email] = {
                    "vectorstore": None,
                    "status": "ready",
                    "empty_workspace": True,
                    "requires_browser_sync": True,
                    "config": default_config.copy(),
                }
            else:
                sessions[real_email] = {"status": "indexing"}
                try:
                    from chunking import chunk_documents
                    from embeddings_provider import get_embeddings
                    from sync_manager import compute_config_fingerprint, save_manifest_atomic
                    from langchain_community.vectorstores import FAISS

                    docs = load_documents(real_email)
                    chunks = chunk_documents(
                        docs,
                        strategy="structure_aware",
                        chunk_size=192,
                        chunk_overlap=48,
                        contextual_enrichment=True,
                    ) if docs else []
                    print(f"[API_LOGIN] Ingestion counts for {real_email}: docs={len(docs)}, chunks={len(chunks)}")
                    if not chunks:
                        sessions[real_email] = {
                            "vectorstore": None,
                            "status": "ready",
                            "empty_workspace": True,
                            "config": default_config.copy(),
                        }
                    else:
                        embeddings = get_embeddings()
                        vectorstore = FAISS.from_documents(chunks, embeddings)
                        os.makedirs(index_path, exist_ok=True)
                        vectorstore.save_local(index_path)

                        emb_provider = os.getenv("EMBEDDING_PROVIDER", "local").strip().lower()
                        emb_model = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001" if emb_provider == "gemini" else "sentence-transformers/all-MiniLM-L6-v2")
                        emb_dims = int(os.getenv("EMBEDDING_DIMENSIONS", "768" if emb_provider == "gemini" else "384"))
                        cfg_fp = compute_config_fingerprint(
                            embedding_model=emb_model,
                            chunking_strategy="structure_aware",
                            chunk_size=192,
                            chunk_overlap=48,
                            contextual_enrichment=True,
                            embedding_provider=emb_provider,
                            embedding_dimensions=emb_dims,
                        )
                        save_manifest_atomic(
                            os.path.join(index_path, "index_manifest.json"),
                            {"schema_version": "1.0", "config_fingerprint": cfg_fp, "documents": {}},
                        )
                        sessions[real_email] = {
                            "vectorstore": vectorstore,
                            "status": "ready",
                            "config": default_config.copy()
                        }
                except Exception as e:
                    if real_email in sessions:
                        del sessions[real_email]
                    raise e

        if claimed_tx and claimed_tx[0] in auth_servers:
            del auth_servers[claimed_tx[0]]

        return {
            "success": True,
            "email": real_email,
            "isNew": is_new,
            "requires_browser_sync": requires_browser_sync,
            "name": profile.get("name"),
            "picture": profile.get("picture"),
            "session_token": _sign_session_token(real_email, mode="personal", sub=profile.get("sub")),
        }
    except Exception as e:
        print(f"[API_LOGIN] Exception occurred during login: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Login failed: {str(e)}")


@app.get("/api/auth/callback", response_class=HTMLResponse)
def auth_callback(request: Request, state: str = "", error: str = ""):
    """Hosted web-server OAuth callback endpoint with escaped output and security headers."""
    sec_headers = {
        "Cache-Control": "no-store, no-cache, must-revalidate",
        "Pragma": "no-cache",
        "Referrer-Policy": "no-referrer",
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'",
    }
    if error:
        safe_err = html.escape(error, quote=True)
        return HTMLResponse(
            content=f"<html><body style='font-family:sans-serif;text-align:center;margin-top:50px;background:#0a0a0a;color:#fff'><h3>Authentication Cancelled</h3><p>{safe_err}</p></body></html>",
            status_code=400,
            headers=sec_headers,
        )
    from auth import complete_hosted_auth_callback
    auth_url_resp = str(request.url)
    if auth_url_resp.startswith("http://") and os.getenv("OAUTH_REDIRECT_URI", "").startswith("https://"):
        auth_url_resp = "https://" + auth_url_resp[len("http://"):]
    ok, msg = complete_hosted_auth_callback(state, auth_url_resp)
    if ok:
        return HTMLResponse(
            content="<html><body style='font-family:sans-serif;text-align:center;margin-top:50px;background:#0a0a0a;color:#fff'><h3>Authentication Successful!</h3><p>This window will close automatically...</p><script>setTimeout(function(){window.close();},500);</script></body></html>",
            status_code=200,
            headers=sec_headers,
        )
    safe_msg = html.escape(msg, quote=True)
    return HTMLResponse(
        content=f"<html><body style='font-family:sans-serif;text-align:center;margin-top:50px;background:#0a0a0a;color:#fff'><h3>Authentication Failed</h3><p>{safe_msg}</p></body></html>",
        status_code=400,
        headers=sec_headers,
    )


@app.get("/google{verification_id}.html", response_class=HTMLResponse)
def google_site_verification(verification_id: str):
    """Serves a Google Search Console HTML verification file if configured via env or backend/."""
    if not verification_id.isalnum():
        raise HTTPException(status_code=404, detail="Not found.")
    filename = f"google{verification_id}.html"
    env_filename = os.getenv("GOOGLE_SITE_VERIFICATION_FILE", "").strip()
    if env_filename and env_filename == filename:
        return HTMLResponse(content=f"google-site-verification: {filename}", status_code=200)
    local_path = os.path.join(BACKEND_DIR, filename)
    if os.path.isfile(local_path):
        with open(local_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read(), status_code=200)
    raise HTTPException(status_code=404, detail="Not found.")


@app.get("/api/auth/status")
def auth_status(user_id: str, tx_id: str):
    """Polls an existing OAuth transaction without regenerating state or auth URLs."""
    cleaned_uid = validate_safe_id(user_id, "user_id")
    tx = auth_servers.get(cleaned_uid)
    if not tx or tx.get("tx_id") != tx_id:
        raise HTTPException(status_code=404, detail="OAuth transaction not found.")
    if tx.get("status") == "pending" and time.time() > tx.get("expires_at", 0):
        tx["status"] = "expired"
        tx["error"] = "OAuth transaction expired."
    return {
        "status": tx.get("status"),
        "email": tx.get("real_email") or cleaned_uid,
        "error": tx.get("error"),
    }

@app.get("/api/conversations")
async def list_conversations(email: str, authorization: Optional[str] = Header(default=None)):
    """Lists all conversations for a user (metadata only)."""
    email = verify_session_access(email, authorization)
    conv_dir = get_conversations_dir(email)
    conversations = []
    
    for filename in os.listdir(conv_dir):
        if filename.endswith(".json"):
            file_path = os.path.join(conv_dir, filename)
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    conversations.append({
                        "id": data["id"],
                        "title": data["title"],
                        "createdAt": data.get("createdAt"),
                        "updatedAt": data.get("updatedAt")
                    })
            except Exception as e:
                print(f"Error reading conversation file {filename}: {e}")
                
    # Sort by updatedAt descending
    conversations.sort(key=lambda x: x.get("updatedAt", ""), reverse=True)
    return conversations

@app.get("/api/conversation/{conv_id}")
async def get_conversation(conv_id: str, email: str, authorization: Optional[str] = Header(default=None)):
    """Loads a full conversation history."""
    email = verify_session_access(email, authorization)
    return load_conversation_file(email, conv_id)

@app.delete("/api/conversation/{conv_id}")
async def delete_conversation(conv_id: str, email: str, authorization: Optional[str] = Header(default=None)):
    """Deletes a conversation from disk."""
    email = verify_session_access(email, authorization)
    conv_id = validate_safe_id(conv_id, "conversation_id")
    file_path = os.path.join(get_conversations_dir(email), f"{conv_id}.json")
    if os.path.exists(file_path):
        os.remove(file_path)
        return {"success": True}
    raise HTTPException(status_code=404, detail="Conversation not found.")

@app.patch("/api/conversation/{conv_id}")
async def rename_conversation(conv_id: str, email: str, req: RenameRequest, authorization: Optional[str] = Header(default=None)):
    """Updates a conversation title."""
    email = verify_session_access(email, authorization)
    conv = load_conversation_file(email, conv_id)
    conv["title"] = req.title
    conv["updatedAt"] = datetime.now().isoformat()
    save_conversation(email, conv)
    return conv

def _extract_tenant_inventory(vs) -> List[dict]:
    if vs is None:
        return []
    seen = {}
    docs_dict = getattr(getattr(vs, "docstore", None), "_dict", {}) or {}
    for d in docs_dict.values():
        meta = getattr(d, "metadata", {}) or {}
        fid = meta.get("file_id") or meta.get("file_name") or meta.get("source")
        if not fid or fid in seen:
            continue
        seen[fid] = {
            "file_id": fid,
            "file_name": meta.get("file_name") or meta.get("title") or str(fid),
            "file_type": meta.get("file_type") or meta.get("mimeType") or "unknown",
            "folder": meta.get("folder") or "root",
            "modified_time": meta.get("modified_time") or meta.get("modifiedTime") or "",
            "source_url": meta.get("source_url") or meta.get("source") or "",
        }
    return list(seen.values())


def _is_greeting_query(q: str) -> bool:
    import re
    norm = re.sub(r"[^\w\s]", "", (q or "").strip().lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    if not norm:
        return False
    greetings = {
        "hi", "hi there", "hello", "hello there", "hey", "hey there",
        "good morning", "good afternoon", "good evening",
        "thanks", "thank you", "thx", "bye", "goodbye",
    }
    return norm in greetings


def _is_inventory_query(q: str) -> bool:
    import re
    ql = re.sub(r"\s+", " ", (q or "").strip().lower())
    ql_clean = re.sub(r"[^\w\s]", " ", ql)
    ql_clean = re.sub(r"\s+", " ", ql_clean).strip()
    # Exclude content-level questions about a document's contents, experiments, or evaluations
    content_exclusions = (
        "corpus", "synthetic", "described", "mentioned", "inside the",
        "used in", "processed during", "evaluation", "experiment",
        "paper", "study", "dataset", "benchmark", "chapter", "section",
    )
    if any(ex in ql_clean for ex in content_exclusions):
        return False
    count_re = re.compile(
        r"\b(how many|count|number of|total(?: number of)?)\s+"
        r"(?:all\s+|my\s+|the\s+|indexed\s+|available\s+|stored\s+)*"
        r"(documents?|files?|pdfs?|docs?)\b"
    )
    list_re = re.compile(
        r"\b(list|show|what|which|display)\s+"
        r"(?:all\s+|my\s+|the\s+|indexed\s+|available\s+)*"
        r"(documents?|files?|pdfs?|docs?)\b"
    )
    return bool(count_re.search(ql_clean) or list_re.search(ql_clean))


def _match_exact_filename(q: str, inventory: List[dict]) -> Optional[dict]:
    ql = (q or "").strip().lower()
    for item in inventory:
        fname = (item.get("file_name") or "").lower()
        if fname and fname in ql:
            return item
    return None


def _format_inventory_response(query: str, inventory: List[dict], total_drive_files: Optional[int] = None) -> str:
    ql = (query or "").lower()
    filtered = (
        [i for i in inventory if "pdf" in (i.get("file_type") or "").lower() or (i.get("file_name") or "").lower().endswith(".pdf")]
        if "pdf" in ql
        else inventory
    )
    if any(kw in ql for kw in ("how many", "count my", "total number of")):
        return str(len(filtered))
    if not filtered:
        return "Your indexed collection currently contains **0 matching documents**."
    label = "document" if len(filtered) == 1 else "documents"
    drive_note = f" out of **{total_drive_files}** Google Drive files" if total_drive_files is not None else ""
    lines = [
        f"Your indexed collection contains **{len(filtered)} {label}**{drive_note} (counted by unique Drive file ID, distinct from chunks):\n",
        "| Filename | Type | Folder | Source |",
        "| --- | --- | --- | --- |",
    ]
    for item in filtered:
        link = f"[Google Drive]({item['source_url']})" if item.get("source_url") else "N/A"
        lines.append(f"| {item['file_name']} | {item['file_type']} | {item['folder']} | {link} |")
    return "\n".join(lines)


@app.post("/api/chat")
async def chat(req: ChatRequest, authorization: Optional[str] = Header(default=None)):
    """Handles chatbot query and streams the token response."""
    user_id = verify_session_access(req.email, authorization)
    if not req.query or not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    validate_safe_id(req.conversation_id, "conversation_id")
    vectorstore = get_user_vectorstore(user_id)
    
    # Load configuration settings, merging overrides if provided
    session_obj = sessions.get(user_id) or sessions.get("demo") or {}
    config = session_obj.get("config", default_config).copy()
    if req.config_overrides:
        config.update(req.config_overrides)
        
    # Load or create conversation history
    try:
        conv = load_conversation_file(user_id, req.conversation_id)
    except HTTPException:
        # Create new conversation structure if it doesn't exist
        conv = {
            "id": req.conversation_id,
            "title": req.query[:40] + ("..." if len(req.query) > 40 else ""),
            "messages": [],
            "createdAt": datetime.now().isoformat(),
            "updatedAt": datetime.now().isoformat()
        }
    
    # Append the user message
    conv["messages"].append({
        "role": "user",
        "content": req.query,
        "timestamp": datetime.now().isoformat()
    })
    
    def _extract_tenant_inventory(vs) -> List[dict]:
        seen = {}
        docs_dict = getattr(getattr(vs, "docstore", None), "_dict", {}) or {}
        for d in docs_dict.values():
            meta = getattr(d, "metadata", {}) or {}
            fid = meta.get("file_id") or meta.get("file_name") or meta.get("source")
            if not fid or fid in seen:
                continue
            seen[fid] = {
                "file_id": fid,
                "file_name": meta.get("file_name") or meta.get("title") or str(fid),
                "file_type": meta.get("file_type") or meta.get("mimeType") or "unknown",
                "folder": meta.get("folder") or "root",
                "modified_time": meta.get("modified_time") or meta.get("modifiedTime") or "",
                "source_url": meta.get("source_url") or meta.get("source") or "",
            }
        return list(seen.values())

    def _is_inventory_query(q: str) -> bool:
        ql = (q or "").strip().lower()
        # Content-level questions about a specific corpus/document must use normal RAG
        content_exclusions = ("corpus", "synthetic", "described", "mentioned", "inside the", "in neuroroute")
        if any(ex in ql for ex in content_exclusions):
            return False
        patterns = (
            "what documents are available",
            "list my indexed",
            "which pdf",
            "how many pdf",
            "how many documents are indexed",
            "how many files are indexed",
            "how many documents do i have",
            "how many files do i have",
            "how many documents are available",
            "count my documents",
            "show my indexed documents",
            "what files are indexed",
            "list all indexed",
            "list all documents",
            "list my documents",
        )
        return any(p in ql for p in patterns)

    def _match_exact_filename(q: str, inventory: List[dict]) -> Optional[dict]:
        ql = (q or "").strip().lower()
        for item in inventory:
            fname = (item.get("file_name") or "").lower()
            if fname and fname in ql:
                return item
        return None

    def response_streamer():
        from query_engine import query_llm_native_stream
        accumulated = []
        latest_sources = []
        prior_history = conv["messages"][:-1]
        try:
            if vectorstore is None:
                msg = (
                    "Your workspace currently has **0 indexed documents**. "
                    "Please ensure your Google Drive contains supported files (PDF, DOCX, TXT, MD, Google Docs/Sheets/Slides) and try syncing again."
                )
                yield f"data: {json.dumps({'sources': [], 'trace': {'intent': 'EMPTY_WORKSPACE'}})}\n\n"
                accumulated.append(msg)
                yield f"data: {json.dumps({'text': msg})}\n\n"
                yield f"data: {json.dumps({'done': True})}\n\n"
            else:
                inventory = _extract_tenant_inventory(vectorstore)
            if _is_inventory_query(req.query):
                trace = {"intent": "DOCUMENT_INVENTORY", "retrieval_mode": "metadata_inventory"}
                yield f"data: {json.dumps({'sources': [], 'trace': trace})}\n\n"
                ql = req.query.lower()
                filtered = (
                    [i for i in inventory if "pdf" in (i.get("file_type") or "").lower() or (i.get("file_name") or "").lower().endswith(".pdf")]
                    if "pdf" in ql
                    else inventory
                )
                if not filtered:
                    msg = "Your indexed collection currently contains **0 matching documents**."
                else:
                    label = "document" if len(filtered) == 1 else "documents"
                    lines = [
                        f"Your indexed collection contains **{len(filtered)} {label}** (distinct from chunks):\n",
                        "| Filename | Type | Folder | Source |",
                        "| --- | --- | --- | --- |",
                    ]
                    for item in filtered:
                        link = f"[Google Drive]({item['source_url']})" if item.get("source_url") else "N/A"
                        lines.append(f"| {item['file_name']} | {item['file_type']} | {item['folder']} | {link} |")
                    msg = "\n".join(lines)
                accumulated.append(msg)
                yield f"data: {json.dumps({'text': msg})}\n\n"
                yield f"data: {json.dumps({'done': True})}\n\n"
            elif (exact_doc := _match_exact_filename(req.query, inventory)) is not None and any(
                kw in req.query.lower() for kw in ("find ", "locate ", "metadata", "link ", "url ", "where is ")
            ):
                trace = {"intent": "EXACT_FILENAME_LOOKUP", "retrieval_mode": "metadata_exact"}
                src = {
                    "citation_id": 1,
                    "file_id": exact_doc["file_id"],
                    "file_name": exact_doc["file_name"],
                    "source_url": exact_doc["source_url"],
                    "excerpt": f"Matched document metadata for {exact_doc['file_name']}.",
                }
                latest_sources = [src]
                yield f"data: {json.dumps({'sources': latest_sources, 'trace': trace})}\n\n"
                link_line = f"- **Source Link**: [{exact_doc['file_name']}]({exact_doc['source_url']})" if exact_doc.get("source_url") else "- **Source Link**: Not available in metadata"
                msg = (
                    f"Found **{exact_doc['file_name']}** [1]:\n\n"
                    f"- **File Type**: `{exact_doc['file_type']}`\n"
                    f"- **Folder**: `{exact_doc['folder']}`\n"
                    f"- **Last Modified**: `{exact_doc['modified_time'] or 'N/A'}`\n"
                    f"{link_line}"
                )
                accumulated.append(msg)
                yield f"data: {json.dumps({'text': msg})}\n\n"
                yield f"data: {json.dumps({'done': True})}\n\n"
            else:
                for ev in query_llm_native_stream(
                    vectorstore=vectorstore,
                    query=req.query,
                    retrieval_count=config["retrieval_count"],
                    model=config["model"],
                    temperature=config["temperature"],
                    retrieval_mode=config.get("retrieval_mode", "adaptive"),
                    conversation_history=prior_history,
                ):
                    etype = ev.get("event")
                    if etype == "sources":
                        latest_sources = ev["sources"]
                        yield f"data: {json.dumps({'sources': latest_sources, 'trace': ev.get('trace')})}\n\n"
                    elif etype == "token":
                        accumulated.append(ev["text"])
                        yield f"data: {json.dumps({'text': ''.join(accumulated)})}\n\n"
                    elif etype == "validation":
                        yield f"data: {json.dumps({'validation': ev['validation']})}\n\n"
                    elif etype == "error":
                        yield f"data: {json.dumps({'error': ev['error']})}\n\n"
                    elif etype == "done":
                        break

            full_response = "".join(accumulated)
            if full_response:
                conv["messages"].append({
                    "role": "assistant",
                    "content": full_response,
                    "sources": latest_sources,
                    "timestamp": datetime.now().isoformat()
                })
                conv["updatedAt"] = datetime.now().isoformat()
                save_conversation(user_id, conv)

            yield "data: [DONE]\n\n"
        except Exception:
            yield f"data: {json.dumps({'error': 'An internal error occurred during generation.'})}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(response_streamer(), media_type="text/event-stream")

@app.get("/health")
def health_check():
    """Lightweight health and readiness endpoint."""
    return {"status": "ok", "app_mode": os.getenv("APP_MODE", "personal")}


@app.post("/api/sync")
def sync_drive(req: LoginRequest, authorization: Optional[str] = Header(default=None)):
    """Incrementally synchronizes Google Drive documents for an authenticated user."""
    if os.getenv("APP_MODE", "personal").lower() == "demo":
        raise HTTPException(status_code=403, detail="Drive synchronization is disabled in demo mode.")
    user_id = verify_session_access(req.email, authorization)
    from drive_loader import list_drive_files
    from embeddings_provider import get_embeddings
    from langchain_google_community import GoogleDriveLoader
    from main import authenticate_drive
    from sync_manager import reconcile_and_sync

    creds = authenticate_drive(user_id, run_server=False)
    drive_files = list_drive_files(user_id)
    loader = GoogleDriveLoader(credentials=creds, folder_id="root")

    def _fetch_text(fmeta: dict):
        fid = fmeta["id"]
        mime = fmeta.get("mimeType", "")
        if mime in ["application/vnd.google-apps.document", "application/vnd.google-apps.presentation"]:
            docs = [loader._load_document_from_id(fid)]
        elif mime == "application/vnd.google-apps.spreadsheet":
            docs = loader._load_sheet_from_id(fid)
        else:
            docs = loader._load_file_from_id(fid)
        docs = [d for d in docs if d is not None and d.page_content]
        return "\n\n".join(d.page_content for d in docs) if docs else None

    index_path = os.path.join(BACKEND_DIR, "user_data", user_id, "faiss_index")
    embeddings = get_embeddings()
    vs, stats = reconcile_and_sync(drive_files, _fetch_text, index_path, embeddings)
    if vs is not None:
        sessions[user_id] = {"vectorstore": vs, "status": "ready", "config": default_config.copy()}
    return stats


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)


# === BROWSER-BASED INGESTION ENDPOINTS ===

class IngestStartRequest(BaseModel):
    email: str


class IngestVectorItem(BaseModel):
    chunk_id: str
    vector: List[float]


class IngestVectorsRequest(BaseModel):
    email: str
    fingerprint: str
    items: List[IngestVectorItem]


class IngestCommitRequest(BaseModel):
    email: str


@app.post("/api/ingest/start")
async def ingest_start(req: IngestStartRequest, authorization: Optional[str] = Header(default=None)):
    """Extracts and chunks Drive documents on the server, creating a browser-embedding transaction."""
    if os.getenv("APP_MODE", "personal").lower() == "demo":
        raise HTTPException(status_code=403, detail="Ingestion is disabled in demo mode.")
    user_id = verify_session_access(req.email, authorization)
    from starlette.concurrency import run_in_threadpool
    from chunking import chunk_documents
    from ingest_manager import start_ingestion_tx

    def _extract_and_chunk():
        docs = load_documents(user_id)
        chunks = chunk_documents(
            docs,
            strategy="structure_aware",
            chunk_size=192,
            chunk_overlap=48,
            contextual_enrichment=True,
        ) if docs else []
        return len(docs), chunks

    doc_count, chunks = await run_in_threadpool(_extract_and_chunk)
    return start_ingestion_tx(BACKEND_DIR, user_id, doc_count, chunks)


@app.get("/api/ingest/{transaction_id}/status")
async def ingest_status(transaction_id: str, email: str, authorization: Optional[str] = Header(default=None)):
    user_id = verify_session_access(email, authorization)
    from ingest_manager import get_tx_status
    return get_tx_status(BACKEND_DIR, user_id, transaction_id)


@app.get("/api/ingest/{transaction_id}/batch")
async def ingest_batch(
    transaction_id: str,
    email: str,
    offset: int = 0,
    limit: int = 8,
    authorization: Optional[str] = Header(default=None),
):
    user_id = verify_session_access(email, authorization)
    from ingest_manager import get_tx_batch
    return get_tx_batch(BACKEND_DIR, user_id, transaction_id, offset=offset, limit=limit)


@app.post("/api/ingest/{transaction_id}/vectors")
async def ingest_vectors(
    transaction_id: str,
    req: IngestVectorsRequest,
    authorization: Optional[str] = Header(default=None),
):
    user_id = verify_session_access(req.email, authorization)
    from ingest_manager import submit_tx_vectors
    return submit_tx_vectors(
        BACKEND_DIR,
        user_id,
        transaction_id,
        req.fingerprint,
        [i.model_dump() for i in req.items],
    )


@app.post("/api/ingest/{transaction_id}/commit")
async def ingest_commit(
    transaction_id: str,
    req: IngestCommitRequest,
    authorization: Optional[str] = Header(default=None),
):
    user_id = verify_session_access(req.email, authorization)
    from ingest_manager import commit_tx
    vs, result = commit_tx(BACKEND_DIR, user_id, transaction_id)
    sessions[user_id] = {
        "vectorstore": vs,
        "status": "ready",
        "empty_workspace": vs is None,
        "config": default_config.copy(),
    }
    return result


@app.delete("/api/ingest/{transaction_id}")
async def ingest_cancel(transaction_id: str, email: str, authorization: Optional[str] = Header(default=None)):
    user_id = verify_session_access(email, authorization)
    from ingest_manager import cancel_tx
    return cancel_tx(BACKEND_DIR, user_id, transaction_id)


# === BROWSER-BASED RETRIEVAL & GENERATION ENDPOINTS ===

class ChatPrepareRequest(BaseModel):
    email: str
    query: str
    conversation_id: str


class ChatRetrieveRequest(BaseModel):
    email: str
    transaction_id: str
    query_vector: Optional[List[float]] = None
    embedding_fingerprint: Optional[str] = None


class RerankScoreItem(BaseModel):
    chunk_id: str
    score: float


class ChatGenerateRequest(BaseModel):
    email: str
    transaction_id: str
    reranker_fingerprint: Optional[str] = None
    scores: Optional[List[RerankScoreItem]] = None


@app.post("/api/chat/prepare")
async def chat_prepare(req: ChatPrepareRequest, authorization: Optional[str] = Header(default=None)):
    user_id = verify_session_access(req.email, authorization)
    if not req.query or not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    validate_safe_id(req.conversation_id, "conversation_id")
    get_user_vectorstore(user_id)
    try:
        conv = load_conversation_file(user_id, req.conversation_id)
        prior = conv.get("messages", [])
    except HTTPException:
        prior = []
    from retrieval_tx_manager import prepare_retrieval_tx
    return prepare_retrieval_tx(BACKEND_DIR, user_id, req.conversation_id, req.query, prior_history=prior)


@app.post("/api/chat/retrieve")
async def chat_retrieve(req: ChatRetrieveRequest, authorization: Optional[str] = Header(default=None)):
    user_id = verify_session_access(req.email, authorization)
    vectorstore = get_user_vectorstore(user_id)
    if vectorstore is None:
        raise HTTPException(status_code=400, detail="No indexed documents found in workspace.")
    from retrieval_tx_manager import execute_retrieval_tx
    return execute_retrieval_tx(
        BACKEND_DIR,
        user_id,
        req.transaction_id,
        vectorstore,
        query_vector=req.query_vector,
        embedding_fingerprint=req.embedding_fingerprint,
    )


@app.post("/api/chat/generate")
async def chat_generate(req: ChatGenerateRequest, authorization: Optional[str] = Header(default=None)):
    user_id = verify_session_access(req.email, authorization)
    from retrieval_tx_manager import finalize_retrieval_candidates
    tx, docs = finalize_retrieval_candidates(
        BACKEND_DIR,
        user_id,
        req.transaction_id,
        reranker_fingerprint=req.reranker_fingerprint,
        scores=[s.model_dump() for s in req.scores] if req.scores else None,
    )

    conv_id = tx["conversation_id"]
    query = tx["query"]
    try:
        conv = load_conversation_file(user_id, conv_id)
    except HTTPException:
        conv = {
            "id": conv_id,
            "title": query[:40] + ("..." if len(query) > 40 else ""),
            "messages": [],
            "createdAt": datetime.now().isoformat(),
            "updatedAt": datetime.now().isoformat(),
        }
    conv["messages"].append({"role": "user", "content": query, "timestamp": datetime.now().isoformat()})

    def _stream():
        from context_builder import build_context_and_registry
        from prompt_builder import build_grounded_prompt
        from query_engine import query_llm_groq

        if _is_greeting_query(query):
            msg = "Hello! Ask me anything about your indexed Google Drive documents."
            yield f"data: {json.dumps({'sources': [], 'trace': {'intent': 'GREETING', 'retrieval_mode': 'deterministic_greeting'}})}\n\n"
            yield f"data: {json.dumps({'delta': msg})}\n\n"
            conv["messages"].append({"role": "assistant", "content": msg, "sources": [], "timestamp": datetime.now().isoformat()})
            conv["updatedAt"] = datetime.now().isoformat()
            save_conversation(user_id, conv)
            yield f"data: {json.dumps({'done': True})}\n\n"
            yield "data: [DONE]\n\n"
            return

        if _is_inventory_query(query):
            vs = get_user_vectorstore(user_id)
            inventory = _extract_tenant_inventory(vs)
            msg = _format_inventory_response(query, inventory)
            yield f"data: {json.dumps({'sources': [], 'trace': {'intent': 'DOCUMENT_INVENTORY', 'retrieval_mode': 'metadata_inventory'}})}\n\n"
            yield f"data: {json.dumps({'delta': msg})}\n\n"
            conv["messages"].append({
                "role": "assistant",
                "content": msg,
                "sources": [],
                "timestamp": datetime.now().isoformat(),
            })
            conv["updatedAt"] = datetime.now().isoformat()
            save_conversation(user_id, conv)
            yield f"data: {json.dumps({'done': True})}\n\n"
            yield "data: [DONE]\n\n"
            return

        sources, _ctx_stats = build_context_and_registry(docs)
        yield f"data: {json.dumps({'sources': sources, 'trace': {'intent': tx['route'], 'retrieval_mode': 'browser_hybrid'}})}\n\n"
        prompt = build_grounded_prompt(sources, query)
        accumulated = []
        try:
            for chunk in query_llm_groq(prompt, temperature=default_config["temperature"]):
                accumulated.append(chunk)
                yield f"data: {json.dumps({'delta': chunk})}\n\n"
            full_response = "".join(accumulated)
            if full_response:
                conv["messages"].append({
                    "role": "assistant",
                    "content": full_response,
                    "sources": sources,
                    "timestamp": datetime.now().isoformat(),
                })
                conv["updatedAt"] = datetime.now().isoformat()
                save_conversation(user_id, conv)
            yield f"data: {json.dumps({'done': True})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(_stream(), media_type="text/event-stream")
