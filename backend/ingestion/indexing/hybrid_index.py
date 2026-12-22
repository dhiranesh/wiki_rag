"""Build sparse BM25 data and dense halfvec HNSW search for hierarchical ingestion."""
import argparse
from pathlib import Path

from backend.ingestion.indexing.pgvector_ingest import (
    DEFAULT_MODEL, connect, load_source, searchable_text, segments,
)

SPARSE_SCHEMA = """
CREATE TABLE IF NOT EXISTS public.rag_sparse_segments (
    doc_id text NOT NULL,
    chunk_id text NOT NULL,
    model_key text NOT NULL,
    source_hash text NOT NULL,
    segment_index integer NOT NULL,
    segment_text text NOT NULL,
    lexemes tsvector GENERATED ALWAYS AS
        (to_tsvector('simple'::regconfig, segment_text)) STORED,
    terms text[] GENERATED ALWAYS AS
        (tsvector_to_array(to_tsvector('simple'::regconfig, segment_text))) STORED,
    token_count integer NOT NULL CHECK (token_count >= 0),
    PRIMARY KEY (doc_id,chunk_id,model_key,source_hash,segment_index),
    FOREIGN KEY (doc_id,chunk_id) REFERENCES public.rag_chunks(doc_id,chunk_id)
);
CREATE INDEX IF NOT EXISTS rag_sparse_terms_gin
    ON public.rag_sparse_segments USING gin(terms);
CREATE INDEX IF NOT EXISTS rag_sparse_profile_idx
    ON public.rag_sparse_segments(model_key);
"""

# BM25 ranks using corpus-level IDF, per-segment lexical frequency and
# document-length normalization. This is not PostgreSQL ts_rank.
BM25_SQL = """
CREATE OR REPLACE FUNCTION public.rag_bm25(
    q text, profile text, top_k integer DEFAULT 10,
    k1 double precision DEFAULT 1.2, b double precision DEFAULT 0.75
) RETURNS TABLE (
    doc_id text, chunk_id text, segment_index integer,
    segment_text text, score double precision
) LANGUAGE sql STABLE AS $$
WITH query_terms AS (
    SELECT DISTINCT x.lexeme
    FROM unnest(to_tsvector('simple'::regconfig, q)) AS x
),
term_array AS (
    SELECT coalesce(array_agg(lexeme), ARRAY[]::text[]) AS terms FROM query_terms
),
stats AS (
    SELECT count(*)::float8 AS n,
           greatest(coalesce(avg(s.token_count), 1), 1)::float8 AS avgdl
    FROM public.rag_sparse_segments s
    JOIN public.rag_chunks c
      ON (c.doc_id,c.chunk_id,c.source_hash)=(s.doc_id,s.chunk_id,s.source_hash)
    WHERE s.model_key=profile
),
matches AS MATERIALIZED (
    SELECT s.doc_id,s.chunk_id,s.source_hash,s.segment_index,s.token_count,
           x.lexeme,cardinality(x.positions)::float8 AS tf
    FROM public.rag_sparse_segments s
    JOIN public.rag_chunks c
      ON (c.doc_id,c.chunk_id,c.source_hash)=(s.doc_id,s.chunk_id,s.source_hash)
    CROSS JOIN LATERAL unnest(s.lexemes) AS x
    JOIN query_terms t ON t.lexeme=x.lexeme
    WHERE s.model_key=profile AND s.terms && (SELECT terms FROM term_array)
),
df AS (SELECT lexeme,count(*)::float8 AS n FROM matches GROUP BY lexeme),
ranked AS MATERIALIZED (
    SELECT m.doc_id,m.chunk_id,m.source_hash,m.segment_index,
           sum(ln(1 + (st.n-df.n+0.5)/(df.n+0.5)) *
               (m.tf*(k1+1))/(m.tf+k1*(1-b+b*m.token_count/st.avgdl)))::float8 AS score
    FROM matches m JOIN df ON df.lexeme=m.lexeme CROSS JOIN stats st
    GROUP BY m.doc_id,m.chunk_id,m.source_hash,m.segment_index
    ORDER BY score DESC,m.doc_id,m.chunk_id,m.segment_index
    LIMIT greatest(0,least(top_k,1000))
)
SELECT r.doc_id,r.chunk_id,r.segment_index,s.segment_text,r.score
FROM ranked r JOIN public.rag_sparse_segments s
 ON (r.doc_id,r.chunk_id,r.source_hash,r.segment_index)=(s.doc_id,s.chunk_id,s.source_hash,s.segment_index)
WHERE s.model_key=profile
ORDER BY r.score DESC,r.doc_id,r.chunk_id,r.segment_index
$$;
"""

DENSE_INDEX = """CREATE INDEX CONCURRENTLY IF NOT EXISTS rag_embeddings_hnsw_cosine
ON public.rag_embeddings USING hnsw ((embedding::halfvec(2048)) halfvec_cosine_ops)"""
DENSE_SEARCH = """
CREATE OR REPLACE FUNCTION public.rag_dense_search(
    q vector(2048), profile text, top_k integer DEFAULT 10
) RETURNS TABLE (
    doc_id text, chunk_id text, segment_index integer,
    segment_text text, distance double precision
) LANGUAGE sql STABLE
SET enable_seqscan = off
SET hnsw.ef_search = 100
SET hnsw.iterative_scan = strict_order
AS $$
WITH candidates AS MATERIALIZED (
    SELECT e.doc_id,e.chunk_id,e.source_hash,e.segment_index,e.segment_text,e.embedding
    FROM public.rag_embeddings e
    WHERE e.model_key=profile
    ORDER BY e.embedding::halfvec(2048) <=> q::halfvec(2048)
    LIMIT greatest(0,least(top_k,1000))*4
)
SELECT c.doc_id,c.chunk_id,c.segment_index,c.segment_text,c.embedding <=> q
FROM candidates c
JOIN public.rag_chunks live
  ON (live.doc_id,live.chunk_id,live.source_hash)=(c.doc_id,c.chunk_id,c.source_hash)
ORDER BY c.embedding <=> q
LIMIT greatest(0,least(top_k,1000))
$$;
"""

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--overlap", type=int, default=64)
    args = parser.parse_args()
    if not 0 <= args.overlap < args.tokens <= 4096:
        parser.error("Require 0 <= overlap < tokens <= 4096")
    # No vision model loading: only the identical local tokenizer.
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    _, chunks = load_source(args.source)
    profile = f"qwen3-vl-embedding-2b:2048:text-last-token:v1:{args.tokens}:{args.overlap}"
    with connect() as conn:
        conn.execute(SPARSE_SCHEMA)
        conn.execute(BM25_SQL)
        conn.execute(DENSE_SEARCH)
        conn.commit()
        total = 0
        with conn.cursor() as cur:
            for doc,chunk,kind,parent,sha,row in chunks:
                batch = []
                for i,segment in enumerate(segments(tokenizer,searchable_text(row),args.tokens,args.overlap)):
                    batch.append((doc,chunk,profile,sha,i,segment,segment))
                cur.executemany("""
                    INSERT INTO public.rag_sparse_segments
                    (doc_id,chunk_id,model_key,source_hash,segment_index,segment_text,token_count)
                    VALUES (%s,%s,%s,%s,%s,%s,
                      (SELECT coalesce(sum(cardinality(positions)),0)::integer
                       FROM unnest(to_tsvector('simple'::regconfig,%s))))
                    ON CONFLICT DO NOTHING
                    """,batch)
                total += len(batch)
            conn.commit()
        print(f"Sparse BM25 segments stored: {total}",flush=True)
        conn.autocommit = True
        conn.execute(DENSE_INDEX)
        print("Dense HNSW halfvec cosine index ready",flush=True)
        rows = conn.execute("SELECT doc_id,chunk_id,score FROM public.rag_bm25(%s,%s,3)",("budget",profile)).fetchall()
        print(f"BM25 test returned {len(rows)} rows: {rows}",flush=True)

if __name__ == "__main__":
    main()
