"""Evaluate the unified RAG backend using Ragas (Faithfulness, ResponseRelevancy, ContextPrecision)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from langchain_openai import ChatOpenAI
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import BaseRagasEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithoutReference,
    ResponseRelevancy,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = WORKSPACE_ROOT / "backend"
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from backend.config import get_backend_config
from backend.retrieval.connectors import QwenEmbedderAdapter
from backend.models import RagQueryRequest
from backend.retrieval.pipeline import BackendRagPipeline

DEFAULT_EVAL_QUERIES = [
    "Explain how artificial neural networks learn via backpropagation",
    "What causes harmful algae blooms in lakes and rivers during summer?",
    "How do support vector machines compare to neural networks for time series prediction?",
]


class QwenRagasEmbeddings(BaseRagasEmbeddings):
    """Adapts local QwenEmbedderAdapter to Ragas BaseRagasEmbeddings."""

    def __init__(self, embedder: QwenEmbedderAdapter) -> None:
        super().__init__()
        self._embedder = embedder

    def embed_query(self, text: str) -> list[float]:
        return self._embedder.embed_queries([text])[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.embed_queries(texts)

    async def aembed_query(self, text: str) -> list[float]:
        return self.embed_query(text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)


def run_evaluation(
    queries: list[str],
    top_k: int = 20,
    rerank_top_n: int = 5,
    merged_top_k: int = 5,
    output_path: Path | None = None,
) -> dict[str, Any]:
    cfg = get_backend_config()
    api_key = cfg.effective_nim_key
    if not cfg.local_llm_enabled and not (api_key or cfg.openrouter_api_key.strip()):
        raise RuntimeError(
            "NVIDIA NIM API key is missing. Set NIM_API_KEY in services/query_preprocessing/.env or backend/.env."
        )

    pipeline = BackendRagPipeline(config=cfg)

    samples: list[SingleTurnSample] = []
    pipeline_records: list[dict[str, Any]] = []

    for q in queries:
        resp = pipeline.run(
            RagQueryRequest(
                query=q,
                session_id=f"ragas_eval_{len(samples)}",
                top_k=top_k,
                rerank_top_n=rerank_top_n,
                merged_top_k=merged_top_k,
                generate_answer=True,
            )
        )
        contexts = [chunk.document for chunk in resp.merged_chunks]
        samples.append(
            SingleTurnSample(
                user_input=resp.original_query,
                retrieved_contexts=contexts,
                response=resp.answer,
            )
        )
        pipeline_records.append(
            {
                "query": resp.original_query,
                "structured_query": resp.structured_query,
                "decomposed_queries": [d.model_dump() for d in resp.decomposed_queries],
                "num_merged_chunks": len(contexts),
                "answer": resp.answer,
                "timings_ms": resp.timings_ms,
            }
        )

    dataset = EvaluationDataset(samples=samples)

    import os
    from dotenv import load_dotenv

    load_dotenv(BACKEND_ROOT / ".env", override=False)
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if cfg.local_llm_enabled:
        judge_api_key = cfg.local_llm_api_key or "local"
        judge_base_url = cfg.local_llm_base_url.strip().rstrip("/")
        judge_model = cfg.local_llm_model
    elif openrouter_key:
        judge_api_key = openrouter_key
        judge_base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip()
        judge_model = os.getenv("OPENROUTER_MODEL", "~recursive/flint-latest:free").strip()
    else:
        judge_api_key = api_key
        nim_base = cfg.nim_base_url.rstrip("/")
        judge_base_url = nim_base if nim_base.endswith("/v1") else f"{nim_base}/v1"
        judge_model = cfg.nim_model

    judge_llm = LangchainLLMWrapper(
        ChatOpenAI(
            model=judge_model,
            api_key=judge_api_key,
            base_url=judge_base_url,
            temperature=0.0,
            max_tokens=4096,
            timeout=cfg.local_llm_timeout if cfg.local_llm_enabled else cfg.nim_timeout,
        )
    )
    ragas_embeddings = QwenRagasEmbeddings(pipeline.embedder)  # type: ignore[arg-type]

    metrics = [
        Faithfulness(),
        ResponseRelevancy(),
        LLMContextPrecisionWithoutReference(),
    ]

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=judge_llm,
        embeddings=ragas_embeddings,
        show_progress=False,
    )

    df = result.to_pandas()
    scores_per_sample = df.to_dict(orient="records")

    summary: dict[str, float | None] = {}
    for col in ("faithfulness", "answer_relevancy", "llm_context_precision_without_reference"):
        if col in df.columns:
            vals = df[col].dropna()
            summary[col] = round(float(vals.mean()), 4) if len(vals) > 0 else None

    payload = {
        "summary_scores": summary,
        "per_sample_scores": scores_per_sample,
        "pipeline_runs": pipeline_records,
    }

    target = output_path or (WORKSPACE_ROOT / "evaluation" / "ragas_eval_results.json")
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG backend with Ragas.")
    parser.add_argument(
        "--queries",
        nargs="+",
        default=DEFAULT_EVAL_QUERIES,
        help="List of queries to evaluate.",
    )
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--rerank-top-n", type=int, default=5)
    parser.add_argument("--merged-top-k", type=int, default=5)
    args = parser.parse_args()

    report = run_evaluation(
        queries=args.queries,
        top_k=args.top_k,
        rerank_top_n=args.rerank_top_n,
        merged_top_k=args.merged_top_k,
    )
    print(json.dumps(report["summary_scores"], indent=2))


if __name__ == "__main__":
    main()
