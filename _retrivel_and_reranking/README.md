# Reranking, Conditional Neighbor Expansion & Master Prompt Assembly

Production module accepting external **DiskANN Top-50 search candidates** per decomposed subquery (`q1..qN`), running **Cross-Encoder reranking** (`nvidia/nemotron-3.5-rerank-8b` + local `CrossEncoder` fallback), **conditional Milvus neighbor expansion** (`id ± 1`, same-article guardrail, `text + text_part_1..3` reconstruction), **two-phase per-subquery assembly** (ordering, token-budget packing, sandwich positioning, global `1..N` `citation_map`), and **Yukta grounded synthesis** via a structured YAML master prompt with **Arize Phoenix (`Rag_eval`)** tracing.

## Run the API Server

```powershell
cd g:\RAG_SYSTEM\_retrivel_and_reranking
python -B -m uvicorn src.app:app --host 0.0.0.0 --port 8001
```

## Endpoints
- `GET /health` — active reranker, LLM, Milvus, and Phoenix status
- `POST /rerank-and-answer` — accepts `{session_id, original_query, structured_query, decomposed_queries, subquery_candidates}` directly from external DiskANN search

## Run Tests

```powershell
cd g:\RAG_SYSTEM\_retrivel_and_reranking
python -m pytest -v
```
