# BGE-M3 GGUF Embedding API

Exposed FastAPI 1024-d dense embedding microservice powered by the local `models/bge-m3-FP16.gguf` model on CUDA `float16`.

## Run & Expose

```powershell
# Local / LAN server (port 8003)
cd g:\RAG_SYSTEM\bge-m3-embedding
python -B -m uvicorn src.app:app --host 0.0.0.0 --port 8003

# Or expose publicly via Cloudflare Quick Tunnel / Serveo
.\scripts\expose.ps1
```

## Endpoints
- `GET /health` — model status, device (`cuda`), dtype (`float16`), dimensions (`1024`)
- `POST /embed` — `{"texts": ["..."], "normalize": true}`
- `POST /v1/embeddings` — OpenAI-compatible `{"input": ["..."]}`

## Run Tests

```powershell
cd g:\RAG_SYSTEM\bge-m3-embedding
python -m pytest -m "not live" -v
python -m pytest tests/test_bge_m3_api.py -m live -s -v
```
