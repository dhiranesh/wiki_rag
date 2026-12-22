# Query preprocessing

The preprocessing layer transforms raw user queries before retrieval. It does not
answer questions or search the database. The Python pipeline normalizes known
terminology, reads per-session conversation state, calls the Yukta LLM once,
validates a three-field JSON response, and updates the conversation state.

The LLM resolves conversation context and pronouns, decomposes independent
information requirements, corrects spelling/terminology, and paraphrases for
semantic and lexical retrieval. Exact dates, amounts, document names and units
must be preserved. The original question is preserved by Python.

## Required components

- `configs/model.yaml`: non-secret model defaults shared by direct and REST calls.
- `configs/prompt.yaml`: one preprocessing prompt with strict output schema.
- `configs/terminology.yaml`: technical and government-document terms.
- `src/config.py`, `models.py`: validated settings and response schema.
- `src/normalizer.py`, `state.py`, `pipeline.py`: transformation and memory.
- `src/yukta_client.py`: remote LLM adapter; `src/tracing.py`: optional Phoenix tracing.
- `endpoint/src/`: optional local FastAPI adapter for another process.

The model defaults are GLM 5.3 Flash via NVIDIA NIM, temperature 0.1, 2048 output
 tokens, non-streaming, with a 45-second timeout. Set `NIM_API_KEY` in the local
`.env` or environment; never commit it. Model settings may be overridden through
environment variables or `.env` (for example `NIM_MODEL`). Optional endpoint-only
model override is supported, but none is set by default.

## Direct usage

```python
from services.query_preprocessing.src import QueryPreprocessor

engine = QueryPreprocessor()
result = engine.preprocess("Compare Kerala's education and health budgets for 2026-27", session_id="demo")
print(result.model_dump_json(indent=2))
```

Reuse the same engine to retain memory across turns. Each returned result has
`original_query`, `structured_query`, and `decomposed_queries` (`id`, `query`).
`result.get_retrieval_queries()` returns deduplicated search strings.

## Local API and tests

```powershell
python -m uvicorn services.query_preprocessing.endpoint.src.app:app --host 127.0.0.1 --port 8004
python -m pytest tests/query_preprocessing tests/query_endpoint -m "not live" -q
$env:RUN_LIVE_YUKTA="1"
python -m pytest tests/query_preprocessing/test_live_yukta.py -q
```

The offline suite uses a mocked LLM client; the live test requires network access
and a valid NIM API key. Set `PHOENIX_ENABLED=false` for local execution without
telemetry. The main API uses this shared engine directly with PostgreSQL hybrid
retrieval; the standalone retrieval evaluation still searches raw questions.
