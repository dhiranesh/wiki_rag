# BGE Reranker v2-m3 Service

Local CUDA `fp16` Cross-Encoder microservice serving `BAAI/bge-reranker-v2-m3` on port `8002` with a NIM-compatible `/rerank` schema for `_retrivel_and_reranking`.

## Run Server

```powershell
cd g:\RAG_SYSTEM\bge-reranker
python -B -m uvicorn src.app:app --host 0.0.0.0 --port 8002
```

## Run Tests

```powershell
cd g:\RAG_SYSTEM\bge-reranker
python -m pytest -m "not live" -v
```
