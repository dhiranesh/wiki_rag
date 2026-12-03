# wiki_rag

Production-ready, parallel Retrieval-Augmented Generation (RAG) system connecting query understanding, dense embeddings, ChromaDB vector search, cross-encoder reranking, and Ragas evaluation.

## Architecture

```
User Query
  │
  ▼
1. Query_preprocessing          ──► Context resolution, normalization & subquery decomposition
  │
  ▼
2. bge-m3-embedding             ──► 1024-d normalized dense embeddings (bge-m3-FP16.gguf)
  │
  ▼
3. ChromaDB (fineweb_collection)──► Parallel HNSW cosine search across subqueries
  │
  ▼
4. reranking_and_query_merging  ──► Parallel NIM nemotron-3.5-rerank-8b / bge-reranker + dedup merge
  │
  ▼
5. backend (FastAPI + Pipeline) ──► Unified REST API (/health, /query, /reset-session) & Ragas eval
```

## Modules

| Directory | Purpose |
| :--- | :--- |
| `backend/` | Unified parallel RAG orchestrator, FastAPI server, CLI runner, and Ragas evaluation |
| `Query_preprocessing/` | Single-call Yukta query normalization, coreference resolution, and decomposition |
| `bge-m3-embedding/` | CUDA FP16 `bge-m3-FP16.gguf` embedding service (`/embed`, `/v1/embeddings`) |
| `bge-reranker/` | Local `BAAI/bge-reranker-v2-m3` FastAPI microservice (`/rerank`) |
| `reranking_and_query_merging/` | Standalone ChromaDB rerank & merge backup pipeline |
| `endpoint_expose/` | Network-exposed FastAPI wrapper for `Query_preprocessing` |
| `_retrivel_and_reranking/` | Milvus/DiskANN retrieval, neighbor expansion, and two-phase context assembly |

> **Note:** `yukta/` is maintained in a separate private repository (`VCoder4646/yukta`) and is intentionally excluded from this repository.

## Quick Start

1. **Configure environment variables** in `Query_preprocessing/.env` and `backend/.env` (never commit `.env` files).
2. **Start the unified backend API:**
   ```powershell
   python backend/run_server.py --serve --port 8000
   ```
3. **Run a single query:**
   ```powershell
   python backend/run_server.py --query "Explain how artificial neural networks learn via backpropagation" --generate
   ```
4. **Run tests:**
   ```powershell
   python -m pytest backend/tests/test_backend_pipeline.py -v
   ```
5. **Run Ragas evaluation:**
   ```powershell
   python backend/evaluate_ragas.py
   ```
