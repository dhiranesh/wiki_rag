# Endpoint Expose (Public REST API)

Exposes [Query_preprocessing](file:///g:/RAG_SYSTEM/Query_preprocessing) over the local network (`0.0.0.0:8000`) and the public internet (via Cloudflare Quick Tunnel / OpenSSH fallback) using FastAPI.

For step-by-step instructions on calling this API from another computer (curl, PowerShell, Python, JS, Swagger, LAN firewall setup), see **[ACCESS_GUIDE.md](file:///g:/RAG_SYSTEM/endpoint_expose/ACCESS_GUIDE.md)**.

## Endpoints

- `GET /health` — service status & active model
- `POST /preprocess` — JSON body `{"query": "...", "session_id": "default"}` → returns:
  ```json
  {
    "original_query": "...",
    "structured_query": "...",
    "decomposed_queries": [{"id": "q1", "query": "..."}]
  }
  ```
- `POST /session/reset` — JSON body `{"session_id": "default"}`

## Run Locally + Expose to the Public Internet

```powershell
cd g:\RAG_SYSTEM\endpoint_expose
.\scripts\expose.ps1
```

Or run only the local/LAN server:

```powershell
cd g:\RAG_SYSTEM\endpoint_expose
python -B -m uvicorn src.app:app --host 0.0.0.0 --port 8000
```

## Arize Phoenix Tracing

The API automatically initializes `phoenix.otel.register(project_name="Rag_eval", batch=True)` at startup and flushes spans on shutdown (fail-open if Phoenix is offline). Override defaults in `endpoint_expose/.env`:

- `PHOENIX_ENABLED=true`
- `PHOENIX_PROJECT_NAME=Rag_eval`
- `PHOENIX_COLLECTOR_ENDPOINT` (optional; defaults to `http://localhost:6006`)
- `PHOENIX_BATCH=true`
- `PHOENIX_API_KEY` (optional)
