# auth.py
import os
import socket
import threading
import time
import uuid
import requests
from urllib.parse import urlparse, parse_qs
from wsgiref.simple_server import make_server
from google_auth_oauthlib.flow import InstalledAppFlow
from google.oauth2.credentials import Credentials
from config import BACKEND_DIR

# Monkeypatch google-auth-oauthlib's redirect receiver to support HTML pages (and auto-close popups)
try:
    import google_auth_oauthlib.flow
    import wsgiref.util
    original_call = google_auth_oauthlib.flow._RedirectWSGIApp.__call__
    
    def custom_wsgi_call(self, environ, start_response):
        # We must ALWAYS save the last request URI so that run_local_server knows the code was received!
        self.last_request_uri = wsgiref.util.request_uri(environ)
        
        if isinstance(self._success_message, str) and self._success_message.strip().startswith("<html"):
            start_response('200 OK', [('Content-Type', 'text/html; charset=utf-8')])
            return [self._success_message.encode('utf-8')]
        return original_call(self, environ, start_response)
        
    google_auth_oauthlib.flow._RedirectWSGIApp.__call__ = custom_wsgi_call
except Exception as e:
    print(f"Failed to patch OAuth success WSGI app: {e}")

# Active authorization servers cache
auth_servers = {}

def get_user_profile(creds) -> dict:
    """Fetches user profile information (name, email, picture) from Google UserInfo endpoint."""
    try:
        if not creds or not creds.token:
            return {}
        response = requests.get(
            "https://www.googleapis.com/oauth2/v3/userinfo",
            headers={"Authorization": f"Bearer {creds.token}"},
            timeout=5
        )
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        print(f"Failed to fetch user profile from Google: {e}")
    return {}

def get_free_port() -> int:
    """Finds a free port on localhost (IPv4)."""
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
    s.close()
    return port

def run_background_auth_server(user_id: str, port: int, login_hint: str = None, ttl_seconds: int = 300):
    """Starts a local server in a background thread for a single OAuth transaction."""
    print(f"[AUTH_SERVER] Init auth server for {user_id} on port {port}")
    SCOPES = [
        'https://www.googleapis.com/auth/drive.readonly',
        'https://www.googleapis.com/auth/userinfo.profile',
        'https://www.googleapis.com/auth/userinfo.email',
        'openid'
    ]
    flow = InstalledAppFlow.from_client_secrets_file(os.path.join(BACKEND_DIR, "credentials.json"), SCOPES)
    flow.redirect_uri = f"http://localhost:{port}/"

    kwargs = {"access_type": "offline", "prompt": "consent"}
    if login_hint:
        kwargs["login_hint"] = login_hint
    auth_url, state = flow.authorization_url(**kwargs)

    tx_id = uuid.uuid4().hex
    now = time.time()
    auth_servers[user_id] = {
        "tx_id": tx_id,
        "flow": flow,
        "state": state,
        "auth_url": auth_url,
        "status": "pending",
        "port": port,
        "created_at": now,
        "expires_at": now + ttl_seconds,
        "real_email": None,
        "error": None,
    }

    def target():
        local_server = None
        try:
            success_html = """
            <html>
            <body style="font-family: sans-serif; text-align: center; margin-top: 50px; background-color: #0a0a0a; color: #ffffff;">
                <h3>Authentication Successful!</h3>
                <p>This window will close automatically...</p>
                <script>
                    setTimeout(function() {
                        window.close();
                    }, 500);
                </script>
            </body>
            </html>
            """
            wsgi_app = google_auth_oauthlib.flow._RedirectWSGIApp(success_html)
            local_server = make_server("localhost", port, wsgi_app)
            local_server.timeout = ttl_seconds
            local_server.handle_request()

            authorization_response = getattr(wsgi_app, "last_request_uri", None)
            if not authorization_response:
                auth_servers[user_id]["status"] = "expired"
                auth_servers[user_id]["error"] = "OAuth callback timed out."
                return

            parsed = urlparse(authorization_response)
            returned_state = parse_qs(parsed.query).get("state", [None])[0]
            if not returned_state or returned_state != state:
                auth_servers[user_id]["status"] = "failed"
                auth_servers[user_id]["error"] = "OAuth state mismatch."
                return

            os.environ.setdefault("OAUTHLIB_INSECURE_TRANSPORT", "1")
            flow.fetch_token(authorization_response=authorization_response)
            creds = flow.credentials

            os.makedirs(os.path.join(BACKEND_DIR, "tokens"), exist_ok=True)
            token_path_session = os.path.join(BACKEND_DIR, "tokens", f"{user_id}_token.json")
            with open(token_path_session, 'w') as token:
                token.write(creds.to_json())

            profile = get_user_profile(creds)
            real_email = profile.get("email")
            if real_email:
                token_path_real = os.path.join(BACKEND_DIR, "tokens", f"{real_email}_token.json")
                with open(token_path_real, 'w') as token:
                    token.write(creds.to_json())
                auth_servers[user_id]["real_email"] = real_email

            auth_servers[user_id]["status"] = "authenticated"
            print(f"[AUTH_SERVER][{user_id}] Authentication finished successfully.")
        except Exception as e:
            print(f"[AUTH_SERVER][{user_id}] Exception occurred in background thread: {e}")
            auth_servers[user_id]["status"] = "failed"
            auth_servers[user_id]["error"] = str(e)
        finally:
            if local_server is not None:
                try:
                    local_server.server_close()
                except Exception:
                    pass

    thread = threading.Thread(target=target)
    thread.daemon = True
    thread.start()
    return auth_servers[user_id]

def authenticate_drive(user_id="default", run_server=True):
    """Authenticate with Google Drive API."""
    SCOPES = [
        'https://www.googleapis.com/auth/drive.readonly',
        'https://www.googleapis.com/auth/userinfo.profile',
        'https://www.googleapis.com/auth/userinfo.email',
        'openid'
    ]
    token_path = os.path.join(BACKEND_DIR, "tokens", f"{user_id}_token.json")
    
    if os.path.exists(token_path):
        try:
            creds = Credentials.from_authorized_user_file(token_path, SCOPES)
            if creds and not creds.expired:
                print("Found existing token.")
                return creds
            elif creds and creds.expired and creds.refresh_token:
                # Refresh standard expired token
                from google.auth.transport.requests import Request
                creds.refresh(Request())
                with open(token_path, 'w') as token:
                    token.write(creds.to_json())
                print("Token refreshed successfully.")
                return creds
            else:
                print("Token corrupted or expired. Reauthenticating...")
        except Exception:
            print("Token corrupted. Reauthenticating...")
            
    if not run_server:
        raise ValueError("Authentication required: No valid token found.")
    
    print("No valid token. Starting authentication flow...")
    flow = InstalledAppFlow.from_client_secrets_file(os.path.join(BACKEND_DIR, "credentials.json"), SCOPES)
    
    # Pass login_hint to pre-fill the email address on Google's consent screen
    if user_id and user_id != "default":
        creds = flow.run_local_server(port=0, login_hint=user_id)
    else:
        creds = flow.run_local_server(port=0)
    
    # Save the credentials for the next run
    os.makedirs(os.path.join(BACKEND_DIR, "tokens"), exist_ok=True)
    with open(token_path, 'w') as token:
        token.write(creds.to_json())
    print("New token stored.")
    
    return creds


def _build_oauth_flow(scopes: list, redirect_uri: str):
    """Builds a Google OAuth Flow from env vars (GOOGLE_CLIENT_ID/SECRET) or credentials.json."""
    from google_auth_oauthlib.flow import Flow

    client_id = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    client_secret = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
    if client_id and client_secret:
        client_config = {
            "web": {
                "client_id": client_id,
                "client_secret": client_secret,
                "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                "token_uri": "https://oauth2.googleapis.com/token",
                "redirect_uris": [redirect_uri],
            }
        }
        return Flow.from_client_config(client_config, scopes=scopes, redirect_uri=redirect_uri)
    creds_path = os.path.join(BACKEND_DIR, "credentials.json")
    return Flow.from_client_secrets_file(creds_path, scopes=scopes, redirect_uri=redirect_uri)


def create_hosted_auth_transaction(user_id: str, redirect_uri: str, login_hint: str = None, ttl_seconds: int = 300) -> dict:
    """Creates a web-server OAuth transaction without starting a local loopback server."""
    SCOPES = [
        "https://www.googleapis.com/auth/drive.readonly",
        "https://www.googleapis.com/auth/userinfo.profile",
        "https://www.googleapis.com/auth/userinfo.email",
        "openid",
    ]
    flow = _build_oauth_flow(SCOPES, redirect_uri)
    kwargs = {"access_type": "offline", "prompt": "consent"}
    if login_hint:
        kwargs["login_hint"] = login_hint
    auth_url, state = flow.authorization_url(**kwargs)

    tx_id = uuid.uuid4().hex
    now = time.time()
    auth_servers[user_id] = {
        "tx_id": tx_id,
        "flow": flow,
        "state": state,
        "auth_url": auth_url,
        "status": "pending",
        "port": None,
        "created_at": now,
        "expires_at": now + ttl_seconds,
        "real_email": None,
        "error": None,
        "claimed": False,
    }
    return auth_servers[user_id]


def complete_hosted_auth_callback(state: str, authorization_response: str) -> tuple:
    """Validates OAuth state, exchanges authorization code, and stores user credentials."""
    target_uid = None
    tx = None
    for uid, entry in list(auth_servers.items()):
        if entry.get("state") == state:
            target_uid = uid
            tx = entry
            break
    if not tx:
        return False, "Invalid or unknown OAuth state."
    if tx.get("status") != "pending":
        return False, "OAuth transaction is no longer pending."
    if time.time() > tx.get("expires_at", 0):
        tx["status"] = "expired"
        tx["error"] = "OAuth transaction expired."
        return False, "OAuth transaction expired."

    try:
        flow = tx["flow"]
        flow.fetch_token(authorization_response=authorization_response)
        creds = flow.credentials

        os.makedirs(os.path.join(BACKEND_DIR, "tokens"), exist_ok=True)
        token_path_session = os.path.join(BACKEND_DIR, "tokens", f"{target_uid}_token.json")
        with open(token_path_session, "w") as token:
            token.write(creds.to_json())

        profile = get_user_profile(creds)
        real_email = profile.get("email")
        if real_email:
            token_path_real = os.path.join(BACKEND_DIR, "tokens", f"{real_email}_token.json")
            with open(token_path_real, "w") as token:
                token.write(creds.to_json())
            tx["real_email"] = real_email

        tx["status"] = "authenticated"
        return True, "Authentication successful."
    except Exception as e:
        tx["status"] = "failed"
        tx["error"] = str(e)
        return False, str(e)
