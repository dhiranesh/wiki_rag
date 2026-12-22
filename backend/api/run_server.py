"""CLI & Uvicorn runner for the unified RAG backend."""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from uuid import uuid4

import uvicorn

BACKEND_ROOT = Path(__file__).resolve().parents[2]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from backend.config import get_backend_config
from backend.models import RagQueryRequest
from backend.retrieval.pipeline import BackendRagPipeline
from backend.tracing import shutdown_phoenix_tracing


def main() -> int | None:
    parser = argparse.ArgumentParser(description="Run the RAG server, one query, or a batch from JSONL.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--serve", action="store_true", help="Start the FastAPI Uvicorn server.")
    mode.add_argument("--query", help="Run a single query without starting HTTP server.")
    mode.add_argument("--questions-file", type=Path, help="JSONL with id and question fields.")
    parser.add_argument("--host", default=None, help="Bind host for Uvicorn.")
    parser.add_argument("--port", type=int, default=None, help="Bind port for Uvicorn.")
    parser.add_argument("--image", type=Path, help="Upload a PNG, JPEG or WebP crop for one query.")
    parser.add_argument("--output", type=Path, help="Write batch responses and trace IDs to JSONL.")
    parser.add_argument("--limit", type=int, help="Run only the first N questions in a batch.")
    parser.add_argument("--session-id", help="Session name, or prefix for batch question IDs.")
    parser.add_argument("--top-k", type=int, default=None, help="Hybrid top-K per sub-query.")
    parser.add_argument("--rerank-top-n", type=int, default=8, help="Reranked top-N per sub-query.")
    parser.add_argument("--merged-top-k", type=int, default=15, help="Final merged chunks count.")
    parser.add_argument("--generate", action="store_true", help="Generate a grounded answer with the configured Yukta model.")
    parser.add_argument("--answers-only", action="store_true", help="Write only question and answer fields.")
    args = parser.parse_args()

    cfg = get_backend_config()

    if args.image and (args.serve or args.questions_file):
        parser.error("--image is only available for a single query")
    if args.questions_file and not args.output:
        parser.error("--questions-file requires --output")
    if args.limit is not None and (not args.questions_file or args.limit < 1):
        parser.error("--limit requires a positive number and --questions-file")
    if args.answers_only and not args.generate:
        parser.error("--answers-only requires --generate")

    if args.query or args.image or args.questions_file:
        options = dict(
            top_k=args.top_k, rerank_top_n=args.rerank_top_n,
            merged_top_k=args.merged_top_k, generate_answer=args.generate,
        )
        pipeline = BackendRagPipeline(config=cfg)
        try:
            if args.questions_file:
                return run_batch(pipeline, args, options)
            image = base64.b64encode(args.image.read_bytes()).decode("ascii") if args.image else None
            response = pipeline.run(RagQueryRequest(
                query=args.query or "", image_base64=image,
                session_id=args.session_id or uuid4().hex, **options,
            ))
            payload = (
                json.dumps({"question": response.original_query, "answer": response.answer}, ensure_ascii=False, indent=2)
                if args.answers_only else response.model_dump_json(indent=2)
            )
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(payload + "\n", encoding="utf-8")
                print(f"Wrote {args.output} (trace_id={response.trace_id})")
            else:
                print(payload)
            return 0
        finally:
            if cfg.phoenix_enabled:
                shutdown_phoenix_tracing()

    uvicorn.run(
        "backend.api.app:app",
        host=args.host or cfg.host,
        port=args.port or cfg.port,
        reload=False,
    )


def run_batch(pipeline, args, options) -> int:
    if args.questions_file.resolve() == args.output.resolve():
        raise ValueError("Use a different path for the batch output.")
    rows = [
        json.loads(line) for line in args.questions_file.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ][:args.limit]
    if not rows:
        raise ValueError("The questions file is empty.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    run_prefix = f"{args.session_id or 'batch'}-{uuid4().hex[:10]}"
    with args.output.open("w", encoding="utf-8") as output:
        for number, row in enumerate(rows, start=1):
            question_id = str(row["id"])
            session_id = f"{run_prefix}/{number}-{question_id}"
            try:
                response = pipeline.run(RagQueryRequest(
                    query=row["question"], session_id=session_id, **options,
                ))
                result = response.model_dump()
                print(f"{question_id}: trace_id={response.trace_id}", file=sys.stderr, flush=True)
            except Exception as exc:
                failed += 1
                result = {"error": str(exc)}
                print(f"{question_id}: {exc}", file=sys.stderr, flush=True)
            if args.answers_only:
                answer = result.get("answer") if result.get("answer_mode") == "generated" else None
                if answer is None and "error" not in result:
                    failed += 1
                    print(f"{question_id}: generated answer unavailable", file=sys.stderr, flush=True)
                row_output = {"question": row["question"], "answer": answer}
            else:
                row_output = {"id": question_id, "session_id": session_id, **result}
            output.write(json.dumps(row_output, ensure_ascii=False) + "\n")
            output.flush()
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
