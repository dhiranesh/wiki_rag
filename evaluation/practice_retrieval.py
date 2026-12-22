"""Run practice questions through BM25, Qwen HNSW and hybrid retrieval."""
import argparse
import json
import time
from pathlib import Path

from psycopg.rows import dict_row
from backend.ingestion.indexing.pgvector_ingest import connect, DEFAULT_MODEL

PROFILE = "qwen3-vl-embedding-2b:2048:text-last-token:v1:1024:64"
ROOT = Path(__file__).resolve().parents[1]

def search(conn, mode, question, vector, k):
    if mode == "bm25":
        fn, params, order = "rag_bm25(%s,%s,%s)", (question, PROFILE, k), "r.score DESC"
    elif mode == "dense":
        fn, params, order = "rag_dense_search(%s::vector,%s,%s)", (vector, PROFILE, k), "r.distance"
    else:
        fn, params, order = "rag_hybrid_search(%s,%s::vector,%s,%s)", (question, vector, PROFILE, k), "r.score DESC"
    sql = f"""SELECT r.*,d.doc_name,c.chunk_type,c.parent_id,
        c.payload->'page_number' AS page_numbers,
        c.payload->>'section_title' AS section_title,
        p.payload->>'section_title' AS parent_title
      FROM public.{fn} r
      JOIN public.rag_documents d USING(doc_id)
      JOIN public.rag_chunks c ON (c.doc_id,c.chunk_id)=(r.doc_id,r.chunk_id)
      LEFT JOIN public.rag_chunks p ON (p.doc_id,p.chunk_id)=(c.doc_id,c.parent_id)
      ORDER BY {order},r.doc_id,r.chunk_id,r.segment_index"""
    with conn.cursor(row_factory=dict_row) as cur:
        rows = cur.execute(sql, params).fetchall()
    # End the read transaction so repeated checks can see committed additions.
    conn.commit()
    return [{"rank": i, **r} for i,r in enumerate(rows,1)]

def counts(conn):
    num = conn.execute("""SELECT
        (SELECT count(*) FROM rag_sparse_segments WHERE model_key=%s),
        (SELECT count(*) FROM rag_embeddings WHERE model_key=%s)
        """,(PROFILE,PROFILE)).fetchone()
    conn.commit()
    return num

def wait_for_dense(conn, timeout):
    end = time.monotonic()+timeout
    while True:
        sparse,dense = counts(conn)
        print(f"Waiting for complete dense corpus: {dense}/{sparse}",flush=True)
        if sparse and dense >= sparse:
            return
        if time.monotonic() >= end:
            raise TimeoutError("Dense ingestion has not completed")
        time.sleep(15)

def run(args):
    questions = [json.loads(line) for line in args.questions.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with connect() as conn:
        if args.wait_for_dense and not args.sparse_only:
            wait_for_dense(conn,args.timeout)
        sparse,dense = counts(conn)
        embedder = None
        if not args.sparse_only:
            if dense < sparse:
                raise RuntimeError("Dense corpus is incomplete; use --wait-for-dense or --sparse-only")
            from services.embeddings.qwen3_vl.model import QwenTextEmbedder
            embedder = QwenTextEmbedder(args.model,args.device)
        temp = args.output.with_suffix(".partial.jsonl")
        with temp.open("w",encoding="utf-8") as out:
            for idx,row in enumerate(questions,1):
                q=row["question"]
                modes = {"bm25":search(conn,"bm25",q,None,args.top_k)}
                if embedder:
                    v = embedder.embed(q)
                    vector = "["+",".join(format(x,".9g") for x in v)+"]"
                    modes["dense"] = search(conn,"dense",q,vector,args.top_k)
                    modes["hybrid"] = search(conn,"hybrid",q,vector,args.top_k)
                result = {"id":row["id"],"question":q,"profile":PROFILE,
                          "corpus_counts":{"dense":dense,"sparse":sparse},"results":modes}
                out.write(json.dumps(result,ensure_ascii=False)+"\n")
                out.flush()
                print(f"{idx}/{len(questions)} {row['id']}: "+", ".join(
                    f"{name}={hits[0]['doc_name']}:{hits[0]['chunk_id']}" if hits else f"{name}=no hits"
                    for name,hits in modes.items()),flush=True)
        temp.replace(args.output)
    print(f"Saved retrieval results: {args.output}",flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions",type=Path)
    parser.add_argument("--output",type=Path,default=ROOT/"storage/artifacts/practice_retrieval.jsonl")
    parser.add_argument("--model",type=Path,default=DEFAULT_MODEL)
    parser.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    parser.add_argument("--top-k",type=int,default=5)
    parser.add_argument("--sparse-only",action="store_true")
    parser.add_argument("--wait-for-dense",action="store_true")
    parser.add_argument("--timeout",type=int,default=900)
    args=parser.parse_args()
    if not 1 <= args.top_k <= 100:
        parser.error("--top-k must be between 1 and 100")
    run(args)

if __name__=="__main__":
    main()
