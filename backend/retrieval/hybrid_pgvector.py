"""Hybrid dense and BM25 retrieval SQL with reciprocal-rank fusion."""
from backend.ingestion.indexing.pgvector_ingest import connect

SQL = """
CREATE OR REPLACE FUNCTION public.rag_hybrid_search(
    query_text text, query_embedding vector(2048), profile text,
    top_k integer DEFAULT 10
) RETURNS TABLE (
    doc_id text, chunk_id text, segment_index integer,
    segment_text text, score double precision,
    dense_distance double precision, bm25_score double precision
) LANGUAGE sql STABLE AS $$
WITH dense AS (
    SELECT d.*, row_number() OVER (ORDER BY d.distance, d.doc_id, d.chunk_id, d.segment_index) AS rank
    FROM public.rag_dense_search(query_embedding, profile, greatest(0,least(top_k,100))*4) d
),
sparse AS (
    SELECT s.*, row_number() OVER (ORDER BY s.score DESC, s.doc_id, s.chunk_id, s.segment_index) AS rank
    FROM public.rag_bm25(query_text, profile, greatest(0,least(top_k,100))*4) s
)
SELECT coalesce(d.doc_id,s.doc_id), coalesce(d.chunk_id,s.chunk_id),
       coalesce(d.segment_index,s.segment_index),coalesce(d.segment_text,s.segment_text),
       coalesce(1.0/(60+d.rank),0)::float8 + coalesce(1.0/(60+s.rank),0)::float8 AS score,
       d.distance,s.score
FROM dense d FULL OUTER JOIN sparse s USING(doc_id,chunk_id,segment_index)
ORDER BY 5 DESC, 1, 2, 3
LIMIT greatest(0,least(top_k,100))
$$;
"""

def install():
    with connect() as conn:
        conn.execute(SQL)
        conn.commit()
        print("Hybrid reciprocal-rank fusion function installed",flush=True)

if __name__ == "__main__":
    install()
