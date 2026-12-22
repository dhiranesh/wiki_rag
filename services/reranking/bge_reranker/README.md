# Text-only BGE Reranker v2-m3

Local `BAAI/bge-reranker-v2-m3` sequence classifier scores query/passage text pairs.
The main backend uses it in-process after RRF, before expansion and merging. No
images or visual embeddings are passed. CPU is the default so Qwen retains GPU
memory. Install weights into `models/bge_reranker_v2_m3`; inference loads only
local files. From a network-enabled terminal:

```powershell
git clone https://huggingface.co/BAAI/bge-reranker-v2-m3 models/bge_reranker_v2_m3
```

The main backend defaults to `RERANK_BACKEND=bge_local`; the separate server is
optional. Missing weights return a visible RRF fallback in the backend, or fail
when `RERANK_REQUIRED=true`.

## Run Server

```powershell
cd G:\RAG_SYSTEM
python -B -m uvicorn services.reranking.bge_reranker.src.app:app --host 127.0.0.1 --port 8002
```

## Run Tests

```powershell
cd G:\RAG_SYSTEM
python -m pytest tests/bge_reranker -m "not live" -v
```
