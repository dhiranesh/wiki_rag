"""CLI & Uvicorn runner for the unified RAG backend."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import uvicorn

BACKEND_ROOT = Path(__file__).resolve().parents[2]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from backend.config import get_backend_config
from backend.models import RagQueryRequest
from backend.retrieval.pipeline import BackendRagPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the unified RAG backend server or a single query.")
    parser.add_argument("--serve", action="store_true", help="Start the FastAPI Uvicorn server.")
    parser.add_argument("--host", default=None, help="Bind host for Uvicorn.")
    parser.add_argument("--port", type=int, default=None, help="Bind port for Uvicorn.")
    parser.add_argument("--query", default=None, help="Run a single query directly without starting HTTP server.")
    parser.add_argument("--session-id", default="default", help="Session ID for Query_preprocessing.")
    parser.add_argument("--top-k", type=int, default=None, help="Hybrid top-K per sub-query.")
    parser.add_argument("--rerank-top-n", type=int, default=8, help="Reranked top-N per sub-query.")
    parser.add_argument("--merged-top-k", type=int, default=15, help="Final merged chunks count.")
    parser.add_argument("--generate", action="store_true", help="Generate a grounded answer via Yukta/NIM.")
    args = parser.parse_args()

    cfg = get_backend_config()

    if args.query:
        pipeline = BackendRagPipeline(config=cfg)
        resp = pipeline.run(
            RagQueryRequest(
                query=args.query,
                session_id=args.session_id,
                top_k=args.top_k,
                rerank_top_n=args.rerank_top_n,
                merged_top_k=args.merged_top_k,
                generate_answer=args.generate,
            )
        )
        print(json.dumps(resp.model_dump(), indent=2, ensure_ascii=False))
        return

    uvicorn.run(
        "backend.api.app:app",
        host=args.host or cfg.host,
        port=args.port or cfg.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
