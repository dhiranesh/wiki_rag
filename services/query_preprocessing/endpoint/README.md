# Local query preprocessing REST API

Optional FastAPI adapter for the shared Python preprocessing engine. It uses the
same model configuration in `../configs/model.yaml` and the core `.env` API key.
No tunnel or public exposure helper is required.

```powershell
python -m uvicorn services.query_preprocessing.endpoint.src.app:app --host 127.0.0.1 --port 8004
```

- `GET /health`: service status and configured model (not an upstream connectivity check).
- `POST /preprocess`: `{"query":"...","session_id":"..."}` returns the structured query and subqueries.
- `POST /session/reset`: `{"session_id":"..."}` clears conversation state.

If `ENDPOINT_API_KEY` is configured in `endpoint/.env`, send it with the
`X-API-Key` request header. Keep the service bound to localhost for local development.
