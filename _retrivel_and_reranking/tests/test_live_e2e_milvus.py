"""Read-only live end-to-end integration test against Milvus (wikipedia_en) and FastAPI.

Run via pytest:
    cd g:/RAG_SYSTEM/_retrivel_and_reranking
    python -m pytest tests/test_live_e2e_milvus.py -m live -s -v

Or run directly as a script:
    cd g:/RAG_SYSTEM/_retrivel_and_reranking
    python tests/test_live_e2e_milvus.py
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import requests

MODULE_ROOT = Path(__file__).resolve().parent.parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

MILVUS_HOST = "127.0.0.1"
MILVUS_PORT = 19530
MILVUS_URI = f"http://{MILVUS_HOST}:{MILVUS_PORT}"
COLLECTION_NAME = "wikipedia_en"

_UNRENDERED_PLACEHOLDERS = (
    "{original_query}",
    "{decomposed_queries_xml}",
    "{used_context_tokens}",
    "{max_context_budget}",
    "{evidence_bundle_xml}",
    "{last_query_id}",
    "{{",
    "}}",
)


def _check_tcp_open(host: str, port: int, timeout: float = 2.0) -> tuple[bool, str]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect((host, port))
        return True, "open"
    except Exception as exc:
        return False, str(exc)
    finally:
        sock.close()


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _preflight_milvus() -> Any:
    from pymilvus import MilvusClient

    ok, detail = _check_tcp_open(MILVUS_HOST, MILVUS_PORT, timeout=2.5)
    if not ok:
        raise RuntimeError(
            f"Live Milvus at {MILVUS_URI} is unreachable ({detail}). "
            "Start Milvus or open your SSH tunnel to 127.0.0.1:19530 before running live e2e."
        )

    client = MilvusClient(uri=MILVUS_URI)
    assert client.has_collection(COLLECTION_NAME), f"Collection '{COLLECTION_NAME}' does not exist."

    load_state = client.get_load_state(collection_name=COLLECTION_NAME)
    stats = client.get_collection_stats(collection_name=COLLECTION_NAME)
    index_info = client.describe_index(collection_name=COLLECTION_NAME, index_name="embedding")

    print("\n=== 1. MILVUS PREFLIGHT (READ-ONLY) ===")
    print(f"URI: {MILVUS_URI} | Collection: {COLLECTION_NAME}")
    print(f"Load state: {load_state}")
    print(f"Collection stats: {stats}")
    print(f"Index info (embedding): {index_info}")
    return client


def _run_external_diskann_search(client: Any) -> tuple[dict[str, Any], float]:
    """Read-only: grab 2 real 1024-d embeddings from wikipedia_en and run Top-50 DiskANN search."""
    seed_rows = client.query(
        collection_name=COLLECTION_NAME,
        filter="id >= 0",
        limit=2,
        output_fields=["id", "title", "url", "text", "embedding"],
    )
    assert len(seed_rows) == 2, f"Expected 2 seed rows from {COLLECTION_NAME}, got {len(seed_rows)}"

    q1_row, q2_row = seed_rows[0], seed_rows[1]
    q1_text = f"Explain {q1_row['title']}"
    q2_text = f"Explain {q2_row['title']}"

    subquery_candidates: dict[str, list[dict[str, Any]]] = {}
    t0 = time.perf_counter()

    print("\n=== 2. EXTERNAL DISKANN TOP-50 SEARCH ===")
    for qid, qtext, vec in (
        ("q1", q1_text, q1_row["embedding"]),
        ("q2", q2_text, q2_row["embedding"]),
    ):
        assert len(vec) == 1024, f"Expected 1024-d embedding, got {len(vec)}"
        hits = client.search(
            collection_name=COLLECTION_NAME,
            data=[vec],
            anns_field="embedding",
            limit=50,
            search_params={"metric_type": "COSINE", "params": {"search_list": 100}},
            output_fields=["id", "title", "url", "text"],
        )[0]

        candidates = []
        for h in hits:
            entity = h.get("entity", h)
            candidates.append(
                {
                    "id": int(entity["id"]),
                    "title": str(entity.get("title", "")),
                    "url": str(entity.get("url", "")),
                    "text": str(entity.get("text", "")),
                    "score": float(h.get("distance", h.get("score", 0.0))),
                }
            )
        subquery_candidates[qid] = candidates

        print(f"\n[{qid}] {qtext} -> {len(candidates)} hits. Top-5:")
        for top in candidates[:5]:
            print(f"  id={top['id']} | title={top['title']!r} | score={top['score']:.4f}")

    diskann_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    payload = {
        "session_id": "live-e2e-milvus",
        "original_query": f"{q1_text} and {q2_text}",
        "structured_query": f"{q1_text} and {q2_text}",
        "decomposed_queries": [
            {"id": "q1", "query": q1_text},
            {"id": "q2", "query": q2_text},
        ],
        "subquery_candidates": subquery_candidates,
    }
    return payload, diskann_ms


@pytest.mark.live
def test_live_milvus_and_fastapi_end_to_end() -> None:
    try:
        client = _preflight_milvus()
    except RuntimeError as exc:
        pytest.fail(str(exc))

    base_payload, diskann_ms = _run_external_diskann_search(client)

    port = _find_free_port()
    env = os.environ.copy()
    env["MILVUS_URI"] = MILVUS_URI
    env["MILVUS_COLLECTION_NAME"] = COLLECTION_NAME
    env["MILVUS_ENABLED"] = "true"

    proc = subprocess.Popen(
        [sys.executable, "-B", "-m", "uvicorn", "src.app:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(MODULE_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    base_url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(40):
            try:
                hr = requests.get(f"{base_url}/health", timeout=2)
                if hr.status_code == 200:
                    print("\n=== 3. FASTAPI HEALTH ===")
                    print(json.dumps(hr.json(), indent=2))
                    break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("FastAPI server failed to become healthy within 20s.")

        # 3) generate_answer = false -> inspect rendered XML master prompt & global_citation_map
        prompt_only_req = {**base_payload, "generate_answer": False}
        r_prompt = requests.post(f"{base_url}/rerank-and-answer", json=prompt_only_req, timeout=90)
        assert r_prompt.status_code == 200, f"Prompt-only failed: {r_prompt.text}"
        prompt_body = r_prompt.json()

        budget = prompt_body["token_budget"]
        assert budget["used_context_tokens"] <= budget["max_context_budget"]
        assert len(prompt_body["global_citation_map"]) >= 1
        human_xml = prompt_body["assembled_prompt"]["human"]
        for bad in _UNRENDERED_PLACEHOLDERS:
            assert bad not in human_xml, f"Found unrendered placeholder {bad!r} in master prompt!"

        print("\n=== 4. ASSEMBLED PROMPT (generate_answer=false) ===")
        print("Token budget:", json.dumps(budget))
        print("Global citation map:", json.dumps(prompt_body["global_citation_map"], indent=2))
        print("Rendered XML preview (first 1200 chars):\n", human_xml[:1200])

        # 4) generate_answer = true -> full LLM synthesis + citation verification
        full_req = {**base_payload, "generate_answer": True}
        r_full = requests.post(f"{base_url}/rerank-and-answer", json=full_req, timeout=120)
        assert r_full.status_code == 200, f"Full generation failed: {r_full.text}"
        full_body = r_full.json()

        answer = full_body["answer"].strip()
        assert answer, "Generated answer must not be empty."
        gmap = full_body["global_citation_map"]
        inline_ids = [int(m) for m in re.findall(r"\[(\d+)\]", answer)]
        for cid in inline_ids:
            assert str(cid) in gmap, f"Citation [{cid}] missing from global_citation_map keys {list(gmap)}"
        for cid, entry in gmap.items():
            assert entry["id"] <= entry["end_id"], f"Invalid span order in citation {cid}: {entry}"
            assert entry["title"] or entry["url"], f"Missing provenance in citation {cid}: {entry}"

        timings = {"diskann_search_ms": diskann_ms, **full_body.get("timings_ms", {})}
        print("\n=== 5. LIVE ANSWER & STAGE TIMINGS ===")
        print("Answer:\n", answer)
        print("Resolved citations:", json.dumps(full_body["citations"], indent=2))
        print("Stage timings (ms):", json.dumps(timings, indent=2))
    finally:
        proc.terminate()
        try:
            proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()


if __name__ == "__main__":
    test_live_milvus_and_fastapi_end_to_end()
