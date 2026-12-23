# Multimodal RAG Frontend (React + Vite)

React chatbot interface for the **Local Gemma 128K** and **Multimodal RAG HTTP API** pipeline.

## Features

- **Clean chat layout**: User prompts aligned to the right and LLM responses aligned to the left with generous spacing.
- **Image input composer**: File picker and drag-and-drop for JPEG and PNG images up to 10 MiB, with thumbnail preview and zoom.
- **Toggleable sidebar**:
  - **History tab**: Searchable local chat history grouped by date, delete/clear controls, persistent per-chat `session_id`.
  - **Settings tab**: Switch between **RAG API** (`POST /query` & `POST /reset-session`) and **Direct Gemma 128K** (`POST /v1/chat/completions`), configure `X-API-Key`, `generate_answer`, `max_tokens`, `timeout` (`LOCAL_LLM_TIMEOUT`), SSE streaming, system prompt, and **Phoenix** trace URL/project.
- **RAG evidence**: Shows the answer mode, citations, retrieved chunks, source figures, and Phoenix trace ID when available. A **Generated** badge describes how the answer was produced.
- **Light & Dark theme** toggle with responsive mobile drawer.

## Quick Start

> Requires Node.js (LTS 18+ or 20+). If Node.js is not installed yet, install it from <https://nodejs.org/> or run:
> ```powershell
> winget install OpenJS.NodeJS.LTS
> ```

```powershell
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>.

In development mode, `vite.config.js` proxies:
- `/api/rag/*` → `http://127.0.0.1:8000/*` (avoids CORS with the RAG API)
- `/api/gemma/*` → `http://127.0.0.1:1235/*` (avoids CORS with llama.cpp)

You can toggle the dev proxy on/off or point to custom URLs anytime inside **Sidebar → Settings**.

The dev proxy can supply the backend API key from `backend/.env` on the server side. For a direct connection, enter the configured key in the frontend settings if the backend requires one. The frontend request timeout defaults to 1,800 seconds for new settings and can be adjusted in the RAG API section. It controls the browser's wait time.

## Running the Local Backends

### 1) Local Gemma 128K (`G:\RAG_SYSTEM`)
```powershell
.\scripts\serve_gemma_128k.ps1
```

### 2) RAG HTTP API (`G:\RAG_SYSTEM`)
```powershell
$env:Path = 'C:\Program Files\PostgreSQL\18\bin;' + $env:Path
$env:LOCAL_LLM_BASE_URL = 'http://127.0.0.1:1235/v1'
python -m backend.api.run_server --serve --port 8000
```

### 3) Optional Phoenix Tracing
```powershell
uvx arize-phoenix serve
```
Then set `PHOENIX_ENABLED=true`, `PHOENIX_COLLECTOR_ENDPOINT=http://127.0.0.1:6006/v1/traces`, `PHOENIX_PROTOCOL=http/protobuf`, `PHOENIX_PROJECT_NAME=Rag_eval`, and `PHOENIX_BATCH=true` in the RAG API terminal.
