"""Resumable, document-scoped Chandra OCR extraction."""
from __future__ import annotations

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from filelock import FileLock
from services.ocr.chandra.client import NativePDF, server
from backend.ingestion.checkpointing.store import DocumentStore, digest, file_digest

LOG = logging.getLogger(__name__)

def extract(pdf, output, backend, workers, config, checkpoint_root=None):
    fingerprint = file_digest(pdf)
    doc_id = "document_" + fingerprint
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        # Preserve the original output lock and serialize access to a shared
        # checkpoint root when one is configured separately.
        stack.enter_context(FileLock(str(output / (doc_id + ".lock")), timeout=0))
        if checkpoint_root is not None and checkpoint_root.resolve() != output.resolve():
            checkpoint_root.mkdir(parents=True, exist_ok=True)
            stack.enter_context(FileLock(str(checkpoint_root / (doc_id + ".lock")), timeout=0))
        native = NativePDF(pdf)
        try:
            settings = {**config, "prompt_sha256": digest(native.prompt.encode("utf-8"))}
            store = DocumentStore(output, doc_id, fingerprint, native.total, settings, checkpoint_root=checkpoint_root)
            # Repair projections from the last durable commit before starting.
            store.recover_projections()
            if store.state["complete"]:
                store.validate()
                LOG.info("Already complete: %s", pdf)
                return store.output
            with ThreadPoolExecutor(max_workers=workers) as pool:
                start = store.state["processed"] + 1
                while start <= native.total:
                    end = min(native.total, start + workers - 1)
                    futures = {}
                    for page in range(start, end + 1):
                        if not store.cached(page):
                            image = native.render(page, page)[0]
                            scan = native.is_scan(page)
                            futures[page] = pool.submit(store.obtain, page, image, scan, backend, native.prompt)
                    # Requests execute concurrently, but TOC commits never reorder.
                    for page in range(start, end + 1):
                        if page in futures:
                            futures[page].result()
                        store.commit(page)
                        LOG.info("%s page %d/%d committed", pdf.name, page, native.total)
                    start = end + 1
            if file_digest(pdf) != fingerprint:
                raise ValueError("PDF changed during processing")
            store.finish()
            LOG.info("Validated document: %s", store.output)
            return store.output
        finally:
            native.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="PDF file or directory of PDFs")
    storage = Path(__file__).resolve().parents[2] / "storage"
    parser.add_argument("--output", type=Path, default=storage / "artifacts")
    parser.add_argument("--checkpoint-root", type=Path, help="Defaults to storage/checkpoints for the standard output; otherwise OUTPUT/.checkpoints")
    parser.add_argument("--url", default="http://127.0.0.1:9942")
    parser.add_argument("--model", default="chandra-ocr-2")
    parser.add_argument("--model-revision", required=True, help="Stable model/projector identity for resume")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--startup-timeout", type=int, default=240)
    parser.add_argument("--server-exe", type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--mmproj", type=Path)
    parser.add_argument("--gpu-layers", type=int, default=99)
    parser.add_argument("--context-per-slot", type=int, default=16384)
    args = parser.parse_args()
    if args.workers < 1 or args.max_tokens < 1 or args.context_per_slot <= args.max_tokens:
        parser.error("Workers/tokens must be positive and context must exceed output tokens")
    if args.model.lower().find("chandra") == -1:
        parser.error("Only Chandra model names are supported")
    pdfs = sorted(args.input.glob("*.pdf")) if args.input.is_dir() else [args.input]
    if not pdfs or any(p.suffix.lower() != ".pdf" or not p.is_file() for p in pdfs):
        parser.error("Provide an existing PDF or a directory containing PDFs")
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint_root = args.checkpoint_root
    if checkpoint_root is None and args.output.resolve() == (storage / "artifacts").resolve():
        checkpoint_root = storage / "checkpoints"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.output / "pipeline.log", encoding="utf-8")])
    config = {"model": args.model, "revision": args.model_revision, "max_tokens": args.max_tokens,
              "loader": "chandra-ocr==0.3.0", "coordinate_scale": 1000}
    failures = []
    with server(args, args.output / "llama-server.log") as backend:
        for pdf in pdfs:
            try:
                extract(pdf, args.output, backend, args.workers, config, checkpoint_root=checkpoint_root)
            except Exception:
                LOG.exception("Document paused: %s", pdf)
                failures.append(pdf)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

