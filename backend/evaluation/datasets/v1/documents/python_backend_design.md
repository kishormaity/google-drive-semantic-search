# Python Backend Design

The backend uses FastAPI with Pydantic request validation and SSE streaming. User conversations are persisted as JSON files under user_data/{email}/conversations/. Path traversal characters are rejected with HTTP 400.