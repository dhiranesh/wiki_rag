# Query Preprocessing (`yukta`-powered)

Standalone, single-call query understanding, resolution, and decomposition module built inside `Query_preprocessing/` using the `yukta` framework (`g:\RAG_SYSTEM\yukta`). Every query executes **1 Yukta LLM API call** applying all five operations (conversation context resolution, query decomposition, coreference resolution, spelling/terminology correction, and query paraphrasing) to produce the strict 3-field schema:

```json
{
  "original_query": "Exact original user query",
  "structured_query": "Single normalized, contextually resolved and paraphrased query",
  "decomposed_queries": [
    {
      "id": "q1",
      "query": "Single normalized, contextually resolved and paraphrased subquery"
    }
  ]
}
```

## Structure

```text
Query_preprocessing/
├── .env                         # NIM API key & model config (gitignored)
├── .gitignore
├── pyproject.toml
├── configs/
│   ├── prompt.yaml              # Detailed 5-op system prompt + NVIDIA-AI-Blueprints/rag reference prompts
│   └── terminology.yaml         # Canonical technical terms & typo aliases
├── src/
│   ├── __init__.py              # Public exports (preprocess_query, QueryPreprocessor, ...)
│   ├── config.py                # Pydantic settings + YAML config loaders
│   ├── models.py                # Strict Pydantic schemas (PreprocessedQuery, DecomposedQuery)
│   ├── normalizer.py            # Deterministic spelling & technical terminology pre-pass
│   ├── state.py                 # Bounded structured ConversationStateManager
│   ├── yukta_client.py          # yukta.core.Agent + RemoteEndpointClient wrapper
│   └── pipeline.py              # Single-call QueryPreprocessor + preprocess_query()
└── tests/
    ├── test_normalizer.py
    ├── test_state.py
    ├── test_models_and_prompts.py
    ├── test_pipeline_yukta.py   # Offline tests via Mock BaseLLMClient + yukta.Agent
    └── test_live_yukta.py       # Optional live NVIDIA NIM test (RUN_LIVE_YUKTA=1)
```

## Quick Usage

```python
from Query_preprocessing.src import preprocess_query

result = preprocess_query(
    "Explain how vLLM manages KV cache, how paged atention works, and how continuous batching improves throuput.",
    session_id="demo-session",
)
print(result.model_dump_json(indent=2))
```

## Running Tests

```powershell
cd g:\RAG_SYSTEM\Query_preprocessing
pytest -v
```

## Arize Phoenix Observability

Tracing is enabled by default via `phoenix.otel.register` targeting project `Rag_eval`:

- `PHOENIX_ENABLED=true` (set `false` to disable)
- `PHOENIX_PROJECT_NAME=Rag_eval`
- `PHOENIX_COLLECTOR_ENDPOINT` (optional; defaults to `http://localhost:6006`)
- `PHOENIX_BATCH=false` (`true` for batched export, e.g. in `endpoint_expose`)
- `PHOENIX_API_KEY` (optional, for Phoenix Cloud)
