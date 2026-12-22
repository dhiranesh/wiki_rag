# RAG_SYSTEM

Modular RAG workspace with Chandra-only document extraction, local Qwen3-VL
embeddings, PostgreSQL/pgvector hybrid retrieval and grounded answer generation.
The FastAPI query endpoint uses the shared query preprocessing engine and
PostgreSQL hybrid retrieval. Extraction and query-serving are separate.

## Directory structure

```text
backend/
  api/                     Unified FastAPI application and CLI
  ingestion/
    extraction/            Chandra layout and hierarchical TOC parsing
    checkpointing/         Durable cache and synchronized artifacts
    pipeline.py            Resumable ingestion entry point
    chunking/ embedding/   Reserved integration stages
    indexing/              PostgreSQL ingestion, BM25 and HNSW indexes
  retrieval/
    pipeline.py            Unified query orchestrator
    connectors.py          Qwen, PostgreSQL, preprocessing, optional reranking
    reranker.py            Local text-only cross-encoder adapter
    expander.py            Adjacent segments within a hierarchical chunk
    merger.py              Cross-query deduplication and citation context
    hybrid_pgvector.py     PostgreSQL hybrid RRF SQL function
  generation/              Evidence-grounded practice answer generation
  config.py models.py tracing.py
services/
  ocr/chandra/             OCR client, PDF rendering and server lifecycle
  query_preprocessing/     Yukta pipeline and separate endpoint
  embeddings/bge_m3/       Independent optional legacy embedding service (not used by backend)
  embeddings/qwen3_vl/     Local Qwen text embedding adapter
  reranking/bge_reranker/   Cross-encoder microservice
models/qwen3_vl_embedding_2b/ Local Qwen model checkout
models/nemotron_embed_vl/   Retained independent model checkout (unused by current pipeline)
packages/yukta/            Independent private Yukta checkout
packages/shared/          Shared package namespace
evaluation/               Ragas, Phoenix and Natural Questions checkout
storage/                  documents, artifacts, checkpoints, vector_database
tests/                    Central test suite
configs/ infrastructure/ scripts/ docs/
```

## Run from the repository root

Keep existing service-specific .env files at their relocated locations:
backend/.env, services/query_preprocessing/.env, and
services/query_preprocessing/endpoint/.env. Secrets remain ignored by Git.

Install Chandra ingestion dependencies when ready:

```powershell
python -m pip install -r services/ocr/chandra/requirements.txt
```

The existing query services retain their dependency declarations in their
respective pyproject.toml files. Configure DB_HOST, DB_PORT, DB_NAME, DB_USER,
and DB_PASSWORD in the ignored backend/.env; use the existing PostgreSQL database.
Install the Yukta checkout separately
if needed: python -m pip install -e packages/yukta.

## Ingestion

Place PDFs under storage/documents or pass an explicit PDF/directory.
Start the existing Chandra llama.cpp service separately, then use:

```powershell
python -m backend.ingestion.pipeline storage/documents --url http://127.0.0.1:9942 --model-revision YOUR_MODEL_AND_PROJECTOR_REVISION
```

Each uncached page makes one Chandra generation request. Default output:
storage/artifacts/document_<sha256>/document.hocr, toc.md, visual_index.md,
and images/. Durable state is in storage/checkpoints/document_<sha256>/.
A custom --output retains the original OUTPUT/.checkpoints layout unless
--checkpoint-root is specified.

See [Chandra ingestion](docs/chandra_ingestion.md) for server and recovery
details. Extraction artifacts are not automatically converted into hierarchical
JSONL; the existing hierarchical JSONL output can be inserted into PostgreSQL
using the commands in [PostgreSQL ingestion](docs/pgvector_ingestion.md).

Resume missing dense vectors or run practice retrieval:

```powershell
python -m backend.ingestion.indexing.pgvector_ingest --resume-from-sparse --device cuda
python -m evaluation.practice_retrieval "path/to/practice_questions.jsonl" --output storage/artifacts/practice_retrieval_hybrid.jsonl --device cuda
```

## Query API and services

```powershell
python -m backend.api.run_server --serve --port 8000
python -m backend.api.run_server --query "Explain neural networks" --generate
python -m uvicorn services.reranking.bge_reranker.src.app:app --port 8002
python -m uvicorn services.embeddings.bge_m3.src.app:app --port 8003
python -m uvicorn services.query_preprocessing.endpoint.src.app:app --port 8004
```

The API routes use query preprocessing, Qwen, HNSW, BM25 and RRF. Text-only
cross-encoder reranking defaults to local BGE v2-m3 (`RERANK_BACKEND=bge_local`)
on CPU; place the weights in `models/bge_reranker_v2_m3`. Missing weights or
inference failure are reported as `rerank_method=rrf_fallback`; set
`RERANK_REQUIRED=true` to require cross-encoder success. No raw images or visual
embeddings are passed to the reranker. The indexed text includes extracted table
text and image descriptions when present.
The standalone PostgreSQL retrieval evaluation still uses raw questions directly.

## Tests and evaluation

```powershell
python -m unittest discover -s tests/ingestion -v
python -m pytest -m "not live" -v
python -m evaluation.evaluate_ragas
python -m evaluation.phoenix.main
```

Live tests and model loading require independently configured services,
credentials, weights and suitable hardware. No model needs to be loaded for
the Chandra offline tests.
