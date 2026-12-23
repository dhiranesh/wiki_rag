# Local Gemma 128K endpoint

Run these commands from `G:\RAG_SYSTEM`. The launcher uses the downloaded
`models_gemma\gemma-4-E4B-it-Q4_K_M.gguf` file and the workspace llama.cpp
runtime. It opens one 131,072-token slot, with automatic context shifting
disabled. The Qwen text and image encoder and PostgreSQL run separately.

## Start Gemma

```powershell
.\scripts\serve_gemma_128k.ps1
```

Keep that terminal running. The default runtime path is
`storage\llama-cpp-b13368\llama-server.exe`. Use `-ServerPath` to supply a
different compatible binary, or `-GpuLayers 0` if the GPU is needed for
Qwen. This adjusts offloading while keeping the context at 131,072 tokens.

| Operation | Endpoint |
|---|---|
| OpenAI-compatible base URL | `http://127.0.0.1:1235/v1` |
| List models | `GET http://127.0.0.1:1235/v1/models` |
| Generate | `POST http://127.0.0.1:1235/v1/chat/completions` |
| Inspect loaded GGUF and context | `GET http://127.0.0.1:1235/props` |

The model ID is `google/gemma-4-e4b`. The raw endpoint accepts OpenAI-style
messages and uses loopback access. `max_tokens` controls the size of the
new answer. The server's context size controls the capacity for the prompt
and answer together. For especially long requests, increase
`LOCAL_LLM_TIMEOUT` in seconds. This changes the client's wait time without
changing what the model sees.

```powershell
$gemma = 'http://127.0.0.1:1235'
(Invoke-RestMethod "$gemma/props").default_generation_settings.n_ctx
(Invoke-RestMethod "$gemma/v1/models").data.id
$body = @{
    model = 'google/gemma-4-e4b'
    messages = @(@{ role = 'user'; content = 'Reply with the word ready.' })
    max_tokens = 32
    stream = $false
} | ConvertTo-Json -Depth 5
(Invoke-RestMethod "$gemma/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

## Run the full pipeline

In a second PowerShell, load the local PostgreSQL Python driver's DLLs and
run a question or a JSONL file containing `id` and `question`. Existing JSONL
files with saved retrieval results also work. The batch reads the question,
then performs fresh preprocessing and retrieval.

```powershell
$env:Path = 'C:\Program Files\PostgreSQL\18\bin;' + $env:Path
$env:LOCAL_LLM_BASE_URL = 'http://127.0.0.1:1235/v1'
python -m backend.api.run_server --query 'What was the total India–Mauritius trade in FY23?' --generate --answers-only
python -m backend.api.run_server --questions-file '.\questions.jsonl' --generate --answers-only --merged-top-k 8 --output '.\storage\artifacts\answers.jsonl'
```

Every batch item gets a distinct session, including repeated runs. For an
interactive API follow-up, send the same explicit `session_id` to `POST /query`.
The next preprocessing call receives only the previous completed question
and answer for that session. Each successful generated answer replaces that
pair. `POST /reset-session` clears it. Both routes take the configured
`X-API-Key` when authentication is enabled.

To run the RAG HTTP API, use `python -m backend.api.run_server --serve --port 8000`.
`POST /query` accepts `query`, optional `image_base64`, `session_id` and
`generate_answer`. Its full response includes text chunks, citations,
figures and, when tracing is on, the Phoenix trace ID. Fetch original crops
from the `answer_images[].url` paths on the RAG API with the same API key.

`POST /v1/chat/completions` adds a top-level `rag` object containing
`citation_map`, `answer_images`, `trace_id`, and `answer_mode`. With streaming
enabled, the final completion chunk carries this object. The answer mode
`invalid_citations` means the model referenced IDs outside the evidence
returned for that request. A valid ID identifies a source and does not
independently certify the claim.

## Trace a subsequent run with Phoenix

Start the Phoenix server in its own terminal with `uvx arize-phoenix serve`.
Then set the following in the terminal that runs the batch or RAG API.

```powershell
$env:PHOENIX_ENABLED = 'true'
$env:PHOENIX_COLLECTOR_ENDPOINT = 'http://127.0.0.1:6006/v1/traces'
$env:PHOENIX_PROTOCOL = 'http/protobuf'
$env:PHOENIX_PROJECT_NAME = 'Rag_eval'
$env:PHOENIX_BATCH = 'true'
python -m backend.api.run_server --questions-file '.\questions.jsonl' --generate --merged-top-k 8 --output '.\storage\artifacts\traced_answers.jsonl'
```

Open [Phoenix](http://127.0.0.1:6006), choose **Rag_eval**, and open the trace
matching the ID written by the command. The `backend.rag_pipeline` span
contains the text and image branches, including preprocessing, embeddings,
database search, reranking, passage expansion, figure lookup, citation
assembly, and answer generation. Image spans record dimensions and result
metadata without including upload bytes.

[llama.cpp server reference](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) ·
[Phoenix collector configuration](https://arize.com/docs/phoenix/self-hosting/configuration)
