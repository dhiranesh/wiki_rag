"""Arize Phoenix experiment runner evaluating our unified RAG backend on NQ-open.dev."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import string
import sys
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("PHOENIX_ENDPOINT", "http://localhost:6006")

EVULATE_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = EVULATE_ROOT.parents[1]
BACKEND_ROOT = WORKSPACE_ROOT / "backend"
DEFAULT_NQ_PATH = WORKSPACE_ROOT / "evaluation" / "natural-questions" / "nq_open" / "NQ-open.dev.jsonl"

for _p in (BACKEND_ROOT, WORKSPACE_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from phoenix.client import Client  # noqa: E402
from backend.config import BackendConfig  # noqa: E402
from backend.models import RagQueryRequest  # noqa: E402
from backend.retrieval.pipeline import BackendRagPipeline  # noqa: E402


# ---------------------------------------------------------------------------
# Text Normalization & NQ-Open Evaluators
# ---------------------------------------------------------------------------


def _normalize_answer(text: str) -> str:
    """Standard SQuAD/NQ normalization: lowercase, strip punctuation, articles, extra spaces."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(output: dict[str, Any] | None, expected: dict[str, Any]) -> float:
    """1.0 if normalized RAG answer equals any gold answer, else 0.0."""
    if not isinstance(output, dict):
        return 0.0
    pred = _normalize_answer(str(output.get("answer") or ""))
    golds = [_normalize_answer(str(a)) for a in (expected.get("answers") or [])]
    return 1.0 if pred and any(pred == g for g in golds if g) else 0.0


def answer_contains_gold(output: dict[str, Any] | None, expected: dict[str, Any]) -> float:
    """1.0 if any normalized gold answer appears inside the generated RAG answer."""
    if not isinstance(output, dict):
        return 0.0
    pred = _normalize_answer(str(output.get("answer") or ""))
    golds = [_normalize_answer(str(a)) for a in (expected.get("answers") or [])]
    return 1.0 if pred and any(g in pred for g in golds if g) else 0.0


def token_f1(output: dict[str, Any] | None, expected: dict[str, Any]) -> float:
    """Maximum token-level F1 across all gold answers."""
    if not isinstance(output, dict):
        return 0.0
    pred_tokens = _normalize_answer(str(output.get("answer") or "")).split()
    if not pred_tokens:
        return 0.0

    best = 0.0
    for gold in expected.get("answers") or []:
        gold_tokens = _normalize_answer(str(gold)).split()
        if not gold_tokens:
            continue
        common = Counter(pred_tokens) & Counter(gold_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        precision = num_same / len(pred_tokens)
        recall = num_same / len(gold_tokens)
        f1 = (2 * precision * recall) / (precision + recall)
        best = max(best, f1)
    return round(best, 4)


# ---------------------------------------------------------------------------
# Dataset Loader & Experiment Runner
# ---------------------------------------------------------------------------


def load_nq_open_dev(path: Path, limit: int | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    inputs: list[dict[str, Any]] = []
    outputs: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            inputs.append({"question": row["question"]})
            outputs.append({"answers": row.get("answer", [])})
            if limit is not None and len(inputs) >= limit:
                break
    return inputs, outputs


def get_or_create_nq_dataset(
    client: Client,
    dataset_name: str,
    nq_path: Path,
    limit: int | None,
) -> Any:
    try:
        return client.datasets.get_dataset(dataset=dataset_name)
    except Exception:
        inputs, outputs = load_nq_open_dev(nq_path, limit=limit)
        return client.datasets.create_dataset(
            name=dataset_name,
            inputs=inputs,
            outputs=outputs,
            dataset_description=f"NQ-open.dev evaluation split (limit={limit})",
        )


def run_nq_experiment(
    limit: int | None = 5,
    top_k: int = 20,
    rerank_top_n: int = 5,
    merged_top_k: int = 5,
    concurrency: int = 8,
    phoenix_endpoint: str = "http://localhost:6006",
    nq_path: Path = DEFAULT_NQ_PATH,
) -> Any:
    os.environ["PHOENIX_ENDPOINT"] = phoenix_endpoint
    client = Client()

    dataset_name = "NQ-open.dev" if limit is None else f"NQ-open.dev.top{limit}"
    dataset = get_or_create_nq_dataset(client, dataset_name, nq_path, limit=limit)

    cfg = BackendConfig(
        phoenix_enabled=True,
        phoenix_project_name="Rag_eval",
        phoenix_collector_endpoint=f"{phoenix_endpoint.rstrip('/')}/v1/traces",
        phoenix_protocol="http/protobuf",
        nim_disable_thinking=True,
    )
    pipeline = BackendRagPipeline(config=cfg)
    # Preload Qwen and PostgreSQL corpus before concurrent experiment workers start.
    pipeline.embedder.preload()
    pipeline.retriever.count()

    def rag_task(example: Any) -> dict[str, Any]:
        question = example.input["question"]
        ex_id = getattr(example, "id", "default")
        resp = pipeline.run(
            RagQueryRequest(
                query=question,
                session_id=f"nq_dev_{ex_id}",
                top_k=top_k,
                rerank_top_n=rerank_top_n,
                merged_top_k=merged_top_k,
                generate_answer=True,
            )
        )
        return {
            "answer": resp.answer,
            "structured_query": resp.structured_query,
            "decomposed_queries": [d.query for d in resp.decomposed_queries],
            "contexts": [c.document for c in resp.merged_chunks],
            "timings_ms": resp.timings_ms,
        }

    experiment = client.experiments.run_experiment(
        dataset=dataset,
        task=rag_task,
        evaluators=[exact_match, answer_contains_gold, token_f1],
        experiment_name=f"wiki_rag_{dataset_name}_fast",
        timeout=180,
    )
    return experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NQ-open.dev evaluation on our RAG system via Phoenix.")
    parser.add_argument("--limit", type=int, default=3, help="Number of NQ-open.dev examples to run (0 = all 3610).")
    parser.add_argument("--top-k", type=int, default=20, help="Hybrid top-K per sub-query.")
    parser.add_argument("--rerank-top-n", type=int, default=5, help="Reranked top-N per sub-query.")
    parser.add_argument("--merged-top-k", type=int, default=5, help="Final merged chunks count.")
    parser.add_argument("--concurrency", type=int, default=8, help="Concurrent Phoenix experiment workers.")
    parser.add_argument("--phoenix-endpoint", default="http://localhost:6006", help="Arize Phoenix base URL.")
    args = parser.parse_args()

    limit = None if args.limit <= 0 else args.limit
    experiment = run_nq_experiment(
        limit=limit,
        top_k=args.top_k,
        rerank_top_n=args.rerank_top_n,
        merged_top_k=args.merged_top_k,
        concurrency=args.concurrency,
        phoenix_endpoint=args.phoenix_endpoint,
    )
    print("Experiment completed:", getattr(experiment, "id", experiment))


if __name__ == "__main__":
    main()
