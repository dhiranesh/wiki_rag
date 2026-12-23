# RAG System Technical Guide

This guide covers the Windows workspace at `G:\RAG_SYSTEM`. The pipeline answers questions over the indexed document corpus, retrieves source figures from uploaded images or text queries, and returns text and figure citations. Gemma performs language tasks, Qwen produces retrieval embeddings, and PostgreSQL stores the corpus.

## Contents

- [Architecture and technology stack](#architecture-and-technology-stack)
- [Corpus and database layout](#corpus-and-database-layout)
- [Ingestion and indexing](#ingestion-and-indexing)
- [How a request runs](#how-a-request-runs)
- [Startup and verification](#startup-and-verification)
- [API and response format](#api-and-response-format)
- [Batch evaluation](#batch-evaluation)
- [Phoenix tracing](#phoenix-tracing)
- [Troubleshooting](#troubleshooting)

## Architecture and technology stack

```mermaid
flowchart TD
    PDF[PDF documents] --> OCR[Chandra OCR and layout]
    OCR --> SRC[Hierarchical JSONL and source pages]
    SRC --> TXT[Text segments]
    SRC --> CROP[PNG crops by image ID]
    TXT --> QE[Local Qwen embeddings]
    CROP --> QE
    TXT --> PG[PostgreSQL and pgvector]
    QE --> PG
    CROP --> PG
    USER[Text and optional uploaded image] --> API[FastAPI RAG API]
    API --> PRE[Yukta and Gemma preprocessing]
    API --> IMG[Qwen image lookup]
    PRE --> SEARCH[Dense and BM25 search]
    SEARCH <--> PG
    IMG <--> PG
    SEARCH --> MERGE[Rerank, expand, merge and cite]
    IMG --> MERGE
    MERGE --> GEN[Gemma answer generation]
    MERGE --> FIG[Original PNG attachments]
    GEN --> RESP[Answer, citations and figures]
    FIG --> RESP
    API -.-> PHX[Phoenix traces]
```

| Layer | Technology | Responsibility |
|---|---|---|
| Runtime | Python 3.11+, PowerShell | Runs the services, batch jobs and maintenance commands. |
| API | FastAPI, Uvicorn, Pydantic | Validates requests and serves JSON responses and original PNGs. |
| OCR | Chandra OCR and llama.cpp | Extracts page layout, text and visual bounding boxes. |
| Crop processing | Pillow and hOCR matching | Resolves page positions and makes PNG crops using original bounding boxes. |
| Embeddings | Qwen3-VL-Embedding-2B, PyTorch, Transformers | Produces 2,048-dimensional text and image vectors. |
| Storage | PostgreSQL and pgvector | Stores document chunks, both vector indexes, original PNGs and image mappings. |
| Text retrieval | BM25, HNSW, reciprocal rank fusion | Combines lexical and semantic candidates. |
| Reranking | Optional local BGE v2-m3 cross-encoder | Scores text passages against the subquery. Logs show `rrf_fallback` when the model is unavailable and reranking is optional. |
| LLM orchestration | Yukta | Runs preprocessing and synthesis as separate calls. |
| LLM inference | Gemma 4 E4B Q4_K_M on llama.cpp | Serves the configured 131,072-token context through an OpenAI-compatible endpoint. |
| Observability | Arize Phoenix, OpenTelemetry, OpenInference | Collects request and stage spans by trace ID. |
| Evaluation | pytest, JSONL practice runs, Ragas and Phoenix experiments | Tests code behavior and evaluates retrieved evidence and answers. |

### Services and ports

| Service | Default local address | Needed for |
|---|---|---|
| PostgreSQL | `127.0.0.1:5432` | Querying and ingestion |
| Gemma llama.cpp | `http://127.0.0.1:1235/v1` | Yukta preprocessing and answer generation |
| RAG HTTP API | `http://127.0.0.1:8000` | Web and API clients |
| Phoenix UI | `http://127.0.0.1:6006` | Viewing traces |
| Phoenix collector | `http://127.0.0.1:6006/v1/traces` | Receiving HTTP OTLP spans |
| Chandra OCR | `http://127.0.0.1:9942` | Extracting new PDFs |

Qwen runs inside the RAG process. The CLI invokes that same pipeline directly, so a CLI run needs PostgreSQL and Gemma but does not require Uvicorn. Phoenix is optional. Chandra is needed when extracting documents.

### Repository map

| Path | Purpose |
|---|---|
| `backend/api/app.py` | REST API, image serving and OpenAI-compatible chat response |
| `backend/api/run_server.py` | Server, single-query and JSONL batch entry points |
| `backend/retrieval/pipeline.py` | Retrieval, fusion, citations, answer generation and stage tracing |
| `backend/retrieval/image_search.py` | Image vector search, reverse lookup from text chunks and PNG access |
| `backend/ingestion/indexing/` | Hierarchical text ingestion and PostgreSQL indexes |
| `backend/ingestion/images/` | Image inventory, crop recovery, gallery and indexing |
| `services/query_preprocessing/` | Yukta prompt, normalization and conversation state |
| `services/embeddings/qwen3_vl/model.py` | Local Qwen embedding adapter |
| `packages/shared/local_llm.py` | Shared Gemma endpoint settings |
| `evaluation/` | Retrieval benchmarks, Ragas and Phoenix experiments |
| `scripts/serve_gemma_128k.ps1` | Windows launcher for the model server |

## Corpus and database layout

The verified snapshot has 10 documents, 836 hierarchical chunks, 2,433 dense text segments, 2,433 sparse segments, 400 image crops, 400 image vectors and 949 image-to-chunk links. These figures describe the indexed corpus snapshot. Query `/health` for current index counts.

| Table | Contents |
|---|---|
| `rag_documents` | Document IDs, source filenames and hierarchy metadata |
| `rag_chunks` | Original hierarchical chunks with page ranges, table text, image IDs and source hashes |
| `rag_embeddings` | Dense vectors keyed by document, chunk, source hash, segment and model profile |
| `rag_sparse_segments` | Tokenized segments used by BM25 |
| `rag_images` | Original PNG bytes, image ID, source page, description, bounding boxes and hashes |
| `rag_image_embeddings` | Visual vectors keyed by image ID, crop hash and embedding profile |
| `rag_image_chunk_map` | Image IDs linked to document and chunk IDs |

Text uses the profile `qwen3-vl-embedding-2b:2048:text-last-token:v1:1024:64` with 1,024-token segments and a 64-token overlap. Image vector search uses a separate profile and index. One crop can map to multiple chunks, so image vector counts and mapping counts differ.

The indexed hierarchical inputs are in `D:\New folder\CIT_Hackathon_PS03_rag\hierarchical_output`. The crop files, crop manifest and review gallery are under `storage\images`.

## Ingestion and indexing

### Text workflow

1. OCR a PDF with Chandra. The extraction entry point writes hOCR and page artifacts and checkpoints completed pages.
2. Prepare hierarchical JSONL and its matching parent-child relationship files. The main OCR CLI writes extraction artifacts. The indexer takes already prepared hierarchical JSONL.
3. Insert document and chunk metadata, then embed tokenized text segments with Qwen.
4. Build the sparse index, dense HNSW index and hybrid search function using the same profile.

```powershell
Set-Location 'G:\RAG_SYSTEM'
$source = 'D:\New folder\CIT_Hackathon_PS03_rag\hierarchical_output'
python -m backend.ingestion.indexing.pgvector_ingest $source --device cuda
python -m backend.ingestion.indexing.hybrid_index $source
python -m backend.retrieval.hybrid_pgvector
```

Provide a complete chunk snapshot for every document in the input. Re-ingestion removes chunks missing from a supplied document snapshot and clears their dense and sparse records. Retained image links are checked against the updated chunk payload. If ingestion stopped after sparse segments were built, `python -m backend.ingestion.indexing.pgvector_ingest --resume-from-sparse --device cuda` fills missing dense vectors. See [PostgreSQL ingestion](pgvector_ingestion.md) and [Chandra extraction](chandra_ingestion.md).

### Image workflow

1. Read the existing image IDs, descriptions and normalized bounding boxes from the hierarchical JSONL.
2. Resolve the exact rendered page using the hOCR and the source manifest. Archived OCR can restore exact checksum matches.
3. Convert the normalized bounding box to pixel coordinates and write the original PNG crop. Use the manifest and gallery to verify source page, hashes and dimensions.
4. Ingest the verified crop, its Qwen image vector and all of its chunk links. Unchanged crops can reuse their vectors.

```powershell
python -m backend.ingestion.images.pipeline --mode recover --source $source --output storage/images
python -m backend.ingestion.images.gallery --source $source --root storage/images
python -m backend.ingestion.images.pipeline --mode ingest --verified-crops --source $source --output storage/images
```

`--mode recover` uses an existing crop manifest to recover outstanding crops. The `--verified-crops` mode validates manifest entries against the hierarchical source before inserting them. For a pilot, use `--image-id` in place of `--verified-crops`.

## How a request runs

### Text query

1. FastAPI accepts the question and assigns a session ID if the caller omits it.
2. Yukta sends the current question, terminology hint and applicable follow-up context to Gemma. Gemma returns a structured question and one or more search subqueries.
3. Qwen embeds the search queries. PostgreSQL combines dense and BM25 results using reciprocal rank fusion.
4. The optional reranker scores candidate text. The pipeline expands neighboring segments within the same hierarchical chunk and merges evidence across subqueries.
5. The system follows image mappings from the selected chunks. An explicit chart or figure number is ranked before the attachment limit, followed by caption relevance and evidence order.
6. The pipeline numbers the retrieved passages and figures. If answer generation is enabled, Yukta submits this evidence to Gemma and the API returns the answer with its citation map.

### Uploaded image and optional question

1. The API validates PNG, JPEG or WebP input. The decoder checks file size, dimensions and animation.
2. Qwen embeds the pixels and pgvector retrieves similar crop IDs. PostgreSQL joins those IDs to their source chunks.
3. A text question also runs the text retrieval branch. Modality fusion combines the ranked evidence lists.
4. Gemma gets the question, linked text and figure descriptions. The API serves the matching original PNG through its image URL.

### Sessions, grounding and outputs

- A new API session and each batch item start without previous turns.
- A follow-up using the same explicit session ID can use the previous completed question and answer during preprocessing. A newer successful generated answer replaces that pair.
- The answer stage receives the assembled retrieved evidence. The server's 131,072-token setting covers both the prompt and generated tokens. The generation token limit applies only to new output.
- Citation IDs connect the answer to entries in `citation_map`. Unknown IDs cause the backend to return `invalid_citations`. A valid ID identifies a source. Verifying whether that source supports the claim requires evidence checks.
- Values visible only in chart pixels may need verified chart transcription or a vision generation path. The current answer stage reads text and captions. Returning a matching PNG alone does not provide Gemma with its plotted values.

## Startup and verification

### 1. Prepare the workspace

```powershell
Set-Location 'G:\RAG_SYSTEM'
$env:Path = 'C:\Program Files\PostgreSQL\18\bin;' + $env:Path
python --version
Test-Path 'models_gemma\gemma-4-E4B-it-Q4_K_M.gguf'
Test-Path 'models\qwen3_vl_embedding_2b'
Test-Path 'packages\yukta'
Get-Service '*postgres*'
```

Use the existing Python environment on a configured workstation. For a fresh environment with the model files and Yukta checkout available, install the project extras with `python -m pip install -e ".[retrieval,ingestion,test]"` and install the local Yukta checkout with `python -m pip install -e packages/yukta`. The Vulkan llama.cpp executable is expected at `storage\llama-cpp-b13368\llama-server.exe`. Pass `-ServerPath` to the launcher if your runtime is elsewhere.

### 2. Check local configuration

Put local deployment settings in `backend/.env` or set them as PowerShell environment variables. Keep real passwords and API keys in your local configuration.

| Setting | Typical value | Purpose |
|---|---|---|
| `DB_HOST`, `DB_PORT` | `127.0.0.1`, `5432` | PostgreSQL connection |
| `DB_NAME` | `rag_system` | Corpus database |
| `DB_USER`, `DB_PASSWORD` | Your database login | Database authentication |
| `ENDPOINT_API_KEY` | Your RAG API key | Authenticates API queries and crop downloads |
| `LOCAL_LLM_BASE_URL` | `http://127.0.0.1:1235/v1` | Gemma base URL. Yukta adds `/chat/completions`. |
| `LOCAL_LLM_MODEL` | `google/gemma-4-e4b` | Model alias |
| `LOCAL_LLM_TIMEOUT` | `900` seconds by default | Client wait time for long prompts |
| `EMBEDDING_DEVICE` | `cuda` or `cpu` | Where Qwen runs |
| `RERANK_BACKEND` | `bge_local` or `none` | Local cross-encoder or retrieval rank |
| `RERANK_REQUIRED` | `false` | Whether missing or failed reranking blocks the request |
| `PHOENIX_ENABLED` | `false` by default | Enable trace export |

### 3. Start Gemma

In terminal A, start the model and keep the process running:

```powershell
Set-Location 'G:\RAG_SYSTEM'
.\scripts\serve_gemma_128k.ps1
```

In terminal B, check the exact model, context and model alias:

```powershell
$gemma = 'http://127.0.0.1:1235'
$props = Invoke-RestMethod "$gemma/props"
$props.model_path
$props.default_generation_settings.n_ctx
(Invoke-RestMethod "$gemma/v1/models").data.id
```

Expect the GGUF path, `131072` and `google/gemma-4-e4b`. See [the Gemma endpoint guide](local_gemma_endpoint.md) for a direct chat request.

### 4. Start and check the RAG API

```powershell
Set-Location 'G:\RAG_SYSTEM'
$env:Path = 'C:\Program Files\PostgreSQL\18\bin;' + $env:Path
$env:LOCAL_LLM_BASE_URL = 'http://127.0.0.1:1235/v1'
python -m backend.api.run_server --serve --port 8000
```

Use another terminal for API calls:

```powershell
$rag = 'http://127.0.0.1:8000'
Invoke-RestMethod "$rag/health" | ConvertTo-Json -Depth 6
```

Check `dense_records`, `sparse_records`, and `image_index`. The initialized image index should report `index_ready: true`. The first query may load Qwen weights and take longer than later queries. The interactive API schema is available at [localhost:8000/docs](http://127.0.0.1:8000/docs).

## API and response format

| Method and path | Purpose |
|---|---|
| `GET /health` | Runtime and index availability |
| `POST /query` | Query with text, an image upload or both |
| `GET /images/{image_id}` | Fetch the stored PNG for a cited figure |
| `POST /reset-session` | Clear the previous question and answer for a session |
| `GET /v1/models` | List the RAG chat model alias `wiki-rag` |
| `POST /v1/chat/completions` | OpenAI-style chat interface backed by RAG |

Use the configured API key when the RAG server requires one. In the following commands, set `ENDPOINT_API_KEY` in the client terminal to the same value used by the backend.

```powershell
$headers = @{}
if ($env:ENDPOINT_API_KEY) { $headers['X-API-Key'] = $env:ENDPOINT_API_KEY }
$body = @{
    query = 'What was total India-Mauritius trade in FY23?'
    session_id = 'trade-demo'
    generate_answer = $true
    merged_top_k = 4
    image_top_k = 3
} | ConvertTo-Json
$result = Invoke-RestMethod "$rag/query" -Method Post -Headers $headers -ContentType 'application/json' -Body $body
$result.answer
$result.trace_id
$result.citation_map | ConvertTo-Json -Depth 10
```

To query with an image, set `image_base64` from a local file and send the same request shape:

```powershell
$crop = Resolve-Path '.\storage\images\pilot_returned_crop.png'
$body = @{
    query = 'Identify this seal and cite the source page.'
    image_base64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes($crop.Path))
    generate_answer = $true
    image_top_k = 1
} | ConvertTo-Json
$result = Invoke-RestMethod "$rag/query" -Method Post -Headers $headers -ContentType 'application/json' -Body $body
$result.answer
$result.answer_images
if ($result.answer_images.Count -gt 0) {
    Invoke-WebRequest ($rag + $result.answer_images[0].url) -Headers $headers -OutFile '.\storage\artifacts\returned_figure.png'
}
```

| Response field | Meaning |
|---|---|
| `structured_query`, `decomposed_queries` | Preprocessing output and search queries |
| `subquery_results` | Results and rerank method for each search query |
| `merged_chunks`, `assembled_context` | Evidence selected for the request |
| `citation_map` | Maps inline citations to text chunks or original source figures |
| `image_hits` | Visual similarity results from an uploaded-image search |
| `answer_images` | Figure IDs, source page, bounding box, caption, linked citations and PNG URL |
| `answer`, `answer_mode` | Generated text or an explicit fallback mode |
| `trace_id`, `timings_ms` | Phoenix correlation and stage timings |

The OpenAI-compatible route accepts messages under `model: "wiki-rag"`. Send a text message or an inline `data:image/...;base64,...` image in an `image_url` part. The response includes a top-level `rag` object with figures, citations, answer mode and trace ID. For streaming requests the final completion chunk includes this object. Use `/query` when you need the full retrieved context and timings.

## Batch evaluation

Create a UTF-8 JSONL file with one object per line:

```jsonl
{"id":"trade-fy23","question":"What was total India-Mauritius trade in FY23?"}
{"id":"tomato-fy24","question":"According to Chart IV.13, what was all-India tomato production in 2023-24?"}
```

```powershell
python -m backend.api.run_server --questions-file '.\questions.jsonl' --generate --answers-only --output '.\storage\artifacts\answers.jsonl'
python -m backend.api.run_server --questions-file '.\questions.jsonl' --generate --limit 2 --output '.\storage\artifacts\full_answers.jsonl'
python -m pytest -m 'not live' -q
```

The first command writes only question-and-answer objects. The second preserves citations, retrieval details and trace IDs when enabled. The batch reruns retrieval from each `question` field. Evaluate answer correctness, retrieval coverage, attachment availability and abstention separately. For the chart questions, the exact chart should rank first and its number should be confirmed against the original source.

## Phoenix tracing

Start Phoenix in another terminal:

```powershell
Set-Location 'G:\RAG_SYSTEM'
$env:PHOENIX_HOST = '127.0.0.1'
$env:PHOENIX_WORKING_DIR = Join-Path $PWD 'storage\phoenix'
$env:PHOENIX_ALLOW_EXTERNAL_RESOURCES = 'false'
uvx arize-phoenix serve
```

Enable trace export in the RAG terminal **before** starting the API or running a CLI query:

```powershell
$env:PHOENIX_ENABLED = 'true'
$env:PHOENIX_COLLECTOR_ENDPOINT = 'http://127.0.0.1:6006/v1/traces'
$env:PHOENIX_PROTOCOL = 'http/protobuf'
$env:PHOENIX_PROJECT_NAME = 'Rag_eval'
$env:PHOENIX_BATCH = 'true'
python -m backend.api.run_server --query 'What was total India-Mauritius trade in FY23?' --generate --merged-top-k 2 --output '.\storage\artifacts\traced_query.json'
```

Open [Phoenix](http://127.0.0.1:6006), choose **Rag_eval** and use the returned trace ID to locate the run. Expand the root span to see the stages. [Phoenix collector settings](https://arize.com/docs/phoenix/self-hosting/configuration)

| Span | What to inspect |
|---|---|
| `backend.rag_pipeline` | Session ID, modality, answer mode and total duration |
| `backend.query_preprocessing` | Rewritten query, subqueries and preprocessing time |
| `backend.embedding`, `backend.image.embedding` | Embedding stage duration and model |
| `backend.hybrid_search` | Text search and retrieved candidates per subquery |
| `backend.image.search_and_link_chunks` | Image match IDs and linked text |
| `backend.rerank`, `backend.cross_encoder.score` | Rerank activity and fallback behavior |
| `backend.adjacent_chunks`, `backend.query_merge`, `backend.modality_fusion` | Passage expansion and merging |
| `backend.image.lookup_by_chunk`, `backend.context_assembly` | Figures, output evidence and citations |
| `backend.llm_synthesis`, `llm:google/gemma-4-e4b` | Model call, answer and duration |

The last verified live trade query produced USD 554.5 million and 23 Phoenix spans. Its saved response is a useful example of the output shape. [Verified live response](../storage/artifacts/review_fixes_trace.json)

## Troubleshooting

| Symptom | Check and action |
|---|---|
| PostgreSQL driver cannot find `libpq` | Confirm `psycopg[binary]` is available or prepend the PostgreSQL `bin` folder to the process PATH. |
| Gemma reports a context error at 8,192 tokens | Verify `LOCAL_LLM_BASE_URL` points to port 1235 and check `/props` for `131072`. |
| Gemma or Qwen runs out of GPU memory | Restart Gemma with fewer GPU layers using `-GpuLayers`, or use `EMBEDDING_DEVICE=cpu` for Qwen. The launcher retains the 128K context setting. |
| Reranker weights are missing | Check `models/bge_reranker_v2_m3`. Use `RERANK_BACKEND=none` for a deliberate rank-fusion baseline. |
| Image request returns 503 | Confirm `/health` shows a ready image index, the active vector profile has vectors, and matched figures have live text links. |
| A chart appears, but the answer lacks the plotted value | Confirm the value exists in retrieved text or captions. Inspect the source PNG for a manual check. |
| Image fetch returns 401 | Use the same `X-API-Key` for figure downloads as for the query. |
| Trace does not appear | Check that Phoenix is listening, the collector setting includes `/v1/traces`, tracing was enabled before startup, and the process completed or flushed its exports. |
| Follow-up carries the wrong topic | Use a fresh session ID or call `POST /reset-session`. Reuse an ID only for related turns. |
