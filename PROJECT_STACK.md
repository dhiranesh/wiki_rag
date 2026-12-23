# RAG_SYSTEM — Full Technical Stack & Architecture

> Multimodal, hybrid-retrieval Retrieval-Augmented Generation (RAG) system combining document OCR & image ingestion, dense + lexical hybrid search (**PostgreSQL + pgvector**, with legacy **ChromaDB** and **Milvus** backends), cross-encoder reranking, modality fusion, local/remote LLMs (**Gemma 4**, **NVIDIA NIM**, **OpenRouter**, **Gemini**), **Arize Phoenix** OpenInference observability, and **Ragas** / **NQ-open** evaluation.

---

## 1. High-Level Architecture

```mermaid
flowchart TD
    User["User / Client / Arize Phoenix Playground"] --> API["FastAPI Backend (backend/api/app.py)<br/>:8000 | /health, /query, /reset-session, /v1/models, /v1/chat/completions"]

    API --> S1["1. Query Preprocessing<br/>services/query_preprocessing + packages/yukta<br/>(Context resolution, terminology norm, subquery decomposition)"]

    S1 --> S2T["2a. Text Embedding<br/>Qwen3-VL-Embedding-2B / BGE-M3 GGUF"]
    S1 --> S2I["2b. Image Embedding (Optional)<br/>backend/retrieval/image_search.py (Qwen3-VL / Nemotron-Embed-VL)"]

    S2T --> S3T["3a. Hybrid Text Retrieval<br/>PostgreSQL 18 + pgvector (dense + BM25/FTS)<br/>[Legacy: ChromaDB fineweb_collection | Milvus]"]
    S2I --> S3I["3b. Image / Figure Retrieval<br/>pgvector image store + gallery crops"]

    S3T --> S4["4. Reranking & Cross-Encoder<br/>NVIDIA NIM nemotron-3.5-rerank-8b / local bge-reranker-v2-m3"]
    S4 --> S5["5. Adjacent Chunk Expansion<br/>chunk_index ± neighbor_window per doc_id"]
    S5 --> S6["6. Modality Fusion, Merge & Citation Assembly<br/>backend/retrieval/modality_fusion.py + assembler"]
    S3I --> S6

    S6 --> S7["7. Grounded Answer Generation<br/>Primary: Local Gemma 4 128K (llama.cpp :1235) / LM Studio (:1234) / NIM<br/>Backup: OpenRouter (~recursive/flint-latest:free)"]
    S7 --> Out["Structured Answer + Inline [n] Citations + Figures + timings_ms"]

    API -.->|"OpenInference OTLP (:6006/v1/traces)"| Phoenix["Arize Phoenix (Rag_eval)"]
    Eval["evaluation/ (Ragas + NQ-open.dev)"] -.-> API
```

---

## 2. Core Technology Stack

| Layer | Technologies & Versions (`pyproject.toml`) |
| :--- | :--- |
| **Runtime** | Python `>=3.11` |
| **API Framework** | `fastapi>=0.115`, `uvicorn>=0.32`, `pydantic>=2.10`, `pydantic-settings>=2.7`, `requests>=2.32`, `python-dotenv>=1.0`, `pyyaml>=6.0` |
| **Agent Orchestration** | `yukta` (`packages/yukta` — private repo `VCoder4646/yukta`, excluded from public `wiki_rag`) |
| **Primary Vector & Hybrid DB** | **PostgreSQL 18** + **pgvector** (`psycopg[binary]>=3.3`, built from `pgvector/`) |
| **Alternative / Legacy Vector DBs** | **ChromaDB** (`fineweb_collection`, 550,113 × 1024-d cosine HNSW), **Milvus** (`backend/retrieval/milvus`) |
| **Document OCR & Ingestion** | `chandra-ocr==0.3.0`, `beautifulsoup4>=4.12,<5`, `Pillow>=10,<13`, `pypdfium2>=4.30,<6`, `filelock>=3.13,<4` |
| **Multimodal & Text Embeddings** | `Qwen3-VL-Embedding-2B` (`models/qwen3_vl_embedding_2b`), `Nemotron-Embed-VL` (`models/nemotron_embed_vl`), `BGE-M3` FP16 GGUF (`services/embeddings/bge_m3`), `torch>=2.5`, `transformers>=4.45` (up to `>=4.57` for retrieval/pgvector), `accelerate>=1.0`, `gguf>=0.10` |
| **Cross-Encoder Reranking** | `nvidia/nemotron-3.5-rerank-8b` (NVIDIA NIM), `BAAI/bge-reranker-v2-m3` (`services/reranking/bge_reranker`), `torch>=2.5`, `transformers>=4.45` |
| **LLM Inference Backends** | **Local llama.cpp** (`storage/llama-cpp-b13368/llama-server.exe`, `models_gemma/gemma-4-E4B-it-Q4_K_M.gguf`, 131,072 ctx on `:1235/v1`)<br/>**LM Studio** (`http://100.102.176.3:1234/v1` — `google/gemma-4-e4b`, `google/gemma-4-26b-a4b-qat`, etc.)<br/>**NVIDIA NIM** (`https://integrate.api.nvidia.com/v1/chat/completions`)<br/>**OpenRouter Fallback** (`https://openrouter.ai/api/v1` — `~recursive/flint-latest:free`)<br/>**Google Gemini OpenAI-compat** (`https://generativelanguage.googleapis.com/v1beta/openai` — `gemma-4-26b-a4b-it`) |
| **Observability & Tracing** | **Arize Phoenix** (`arize-phoenix-otel>=0.16.1`, `opentelemetry-api`, `openinference-instrumentation`, project **`Rag_eval`**, `:6006/v1/traces`) |
| **Evaluation** | **Ragas** (`ragas`, `langchain-openai`), **Arize Phoenix Experiments** (`arize-phoenix-client`), **Natural Questions** (`evaluation/natural-questions/nq_open/NQ-open.dev.jsonl`) |
| **Testing** | `pytest>=8`, `httpx` |

---

## 3. Repository Directory Structure

```text
G:\RAG_SYSTEM
├── backend/
│   ├── api/
│   │   ├── app.py                   # FastAPI server (/health, /query, /reset-session, /v1/models, /v1/chat/completions)
│   │   └── run_server.py            # CLI & Uvicorn runner (single query, JSONL batch, or HTTP serve)
│   ├── config.py                    # BackendConfig (Pydantic BaseSettings)
│   ├── models.py                    # Request/response, candidate, merged & citation models
│   ├── tracing.py                   # Arize Phoenix (Rag_eval) OpenInference tracing bridge
│   ├── generation/
│   │   ├── milvus.py                # Milvus answer generation helper
│   │   └── practice_answers.py      # Practice QA answer generation
│   ├── ingestion/
│   │   ├── pipeline.py              # End-to-end document ingestion pipeline
│   │   ├── checkpointing/store.py   # Resume/checkpoint store
│   │   ├── chunking/                # Text chunking stage
│   │   ├── embedding/               # Embedding generation stage
│   │   ├── extraction/              # Layout & TOC extraction (layout.py, toc.py)
│   │   ├── images/                  # Figure inventory, gallery, store & image ingestion pipeline
│   │   └── indexing/                # hybrid_index.py, pgvector_ingest.py
│   └── retrieval/
│       ├── connectors.py            # Embedder, DB, preprocessor & reranker connectors
│       ├── pipeline.py              # Main hybrid retrieval orchestrator
│       ├── hybrid_pgvector.py       # PostgreSQL + pgvector dense + lexical hybrid retriever
│       ├── image_search.py          # Multimodal image/figure vector search
│       ├── modality_fusion.py       # Text + image result fusion
│       ├── chroma/                  # ChromaDB backend & adjacent chunk expander
│       ├── legacy_chroma/           # Standalone backup ChromaDB integration script
│       └── milvus/                  # Milvus/DiskANN retrieval & two-phase assembler
├── services/
│   ├── embeddings/
│   │   ├── bge_m3/                  # Local BGE-M3 GGUF FastAPI embedding service
│   │   └── qwen3_vl/                # Qwen3-VL multimodal embedding wrapper (model.py)
│   ├── ocr/chandra/                 # Chandra OCR 0.3.0 service
│   ├── query_preprocessing/         # Query understanding, terminology norm & decomposition
│   └── reranking/bge_reranker/      # Local BAAI/bge-reranker-v2-m3 FastAPI service
├── packages/
│   ├── shared/local_llm.py          # Shared OpenAI-compatible local LLM client helper
│   └── yukta/                       # Private agent framework (excluded from public repo)
├── evaluation/
│   ├── evaluate_ragas.py            # Ragas evaluation (Faithfulness, ResponseRelevancy, ContextPrecision)
│   ├── natural-questions/           # NQ-open datasets (dev/train/efficientqa)
│   └── phoenix/                     # Arize Phoenix experiment runners
├── scripts/
│   ├── serve_gemma_128k.ps1         # Launch local llama.cpp Gemma 4 E4B (131K ctx) on :1235
│   ├── expose_postgres_lan.ps1      # Configure PostgreSQL LAN exposure
│   ├── generate_postgres_lan_tls.py # TLS certificate generation for PostgreSQL LAN
│   └── move_rag_database_to_d.ps1   # Move PostgreSQL/RAG DB storage helper
├── docs/
│   └── local_gemma_endpoint.md      # Local Gemma 128K setup & Phoenix tracing guide
├── configs/                         # Global YAML/config files
├── infrastructure/                  # Deployment/infrastructure configs
├── models/                          # Multimodal embedding model weights (git-ignored)
├── models_gemma/                    # Local Gemma 4 GGUF weights (git-ignored)
├── pgvector/                        # pgvector C extension source & SQL migrations
├── storage/                         # Documents, images, checkpoints, Phoenix DB, llama.cpp (git-ignored)
└── tests/                           # Unit & offline integration tests (backend, bge_m3, bge_reranker, ingestion, query_*)
```

---

## 4. Service Ports & Endpoints

| Service | Default Address | Key Endpoints |
| :--- | :--- | :--- |
| **Unified RAG Backend API** | `http://127.0.0.1:8000` | `GET /health`, `POST /query`, `POST /reset-session`, `GET /v1/models`, `POST /v1/chat/completions` |
| **Local Gemma 4 128K (llama.cpp)** | `http://127.0.0.1:1235/v1` | `GET /props`, `GET /v1/models`, `POST /v1/chat/completions` |
| **Remote LM Studio (Tailscale)** | `http://100.102.176.3:1234/v1` | `GET /v1/models`, `GET /api/v0/models`, `POST /api/v1/models/load`, `POST /v1/chat/completions` |
| **BGE-M3 Embedding Service** | `http://127.0.0.1:8003` | `GET /health`, `POST /embed`, `POST /v1/embeddings` |
| **BGE Reranker Service** | `http://127.0.0.1:8002` | `GET /health`, `POST /rerank` |
| **ChromaDB Helper API** | `http://127.0.0.1:8001` | `GET /api/db/stats`, `POST /api/db/query`, `POST /api/db/get` |
| **Arize Phoenix UI & OTLP** | `http://127.0.0.1:6006` | Web UI, `POST /v1/traces` (`http/protobuf`), gRPC `:4317` |

---

## 5. Observability & Evaluation

### Arize Phoenix Trace Hierarchy (`Rag_eval`)
- `backend.rag_pipeline` (`CHAIN`) — `session.id`, `input.value`, `output.value`, `perf.*_ms`
  - `backend.query_preprocessing` (`CHAIN`) — structured & decomposed sub-queries, `qp.provider`
  - `backend.embedding` (`EMBEDDING`) — model, dim, L2 norm & 5-d vector preview
  - `backend.chroma_search` → `backend.chroma_search.subquery` (`RETRIEVER`) — `retrieval.documents.*`
  - `backend.rerank` → `backend.rerank.subquery` → `backend.cross_encoder.score` (`RERANKER`)
  - `backend.adjacent_chunks` (`RETRIEVER`) — `chunk_index ± neighbor_window` expansion
  - `backend.query_merge` (`CHAIN`) — dedup counts, `merge_score`, `hit_count`
  - `backend.context_assembly` (`CHAIN`) — `[1..K]` citation-numbered context & `approx_tokens`
  - `backend.llm_synthesis` (`LLM`) — model, provider, full prompt & grounded answer

### Evaluation Suites
- **Ragas (`evaluation/evaluate_ragas.py`):** Evaluates `Faithfulness`, `ResponseRelevancy`, and `LLMContextPrecisionWithoutReference`.
- **Natural Questions (`evaluation/natural-questions/nq_open/NQ-open.dev.jsonl`):** 3,610 dev questions evaluated via Phoenix Experiments with `exact_match`, `answer_contains_gold`, and `token_f1`.

---

## 6. Quick Start Commands

```powershell
# 1. Start local Gemma 4 128K endpoint (optional)
.\scripts\serve_gemma_128k.ps1

# 2. Start Arize Phoenix (optional)
uvx arize-phoenix serve

# 3. Start the unified RAG FastAPI server
python -m backend.api.run_server --serve --port 8000

# 4. Run a single CLI query with generation
$env:Path = 'C:\Program Files\PostgreSQL\18\bin;' + $env:Path
python -m backend.api.run_server --query "Your question here" --generate

# 5. Run tests
python -m pytest tests/backend/test_image_pipeline_offline.py -v

# 6. Run Ragas evaluation
python evaluation/evaluate_ragas.py
```

---

## 7. Repositories & Security Hygiene

- **`origin`:** `https://github.com/dhiranesh/wiki_rag` (**Public**)
- **`rag-system`:** `https://github.com/dhiranesh/RAG_SYSTEM`
- **`packages/yukta`:** Maintained separately in private repository `VCoder4646/yukta` (excluded via `.gitignore`).
- All `.env` files, API keys, model weights (`.gguf`, `.bin`, `.safetensors`, `.sqlite3`), and `storage/` runtime data are excluded from version control.
