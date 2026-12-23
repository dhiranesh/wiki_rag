"""Resumable PostgreSQL ingestion for the existing hierarchical JSONL output."""
import argparse
import getpass
import hashlib
import json
import math
import os
import shutil
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = ROOT / "models" / "qwen3_vl_embedding_2b"

SCHEMA = """
CREATE TABLE IF NOT EXISTS public.rag_documents (
    doc_id text PRIMARY KEY,
    doc_name text NOT NULL,
    source_file text NOT NULL,
    relationships jsonb NOT NULL
);
CREATE TABLE IF NOT EXISTS public.rag_chunks (
    doc_id text NOT NULL REFERENCES public.rag_documents(doc_id),
    chunk_id text NOT NULL,
    chunk_type text NOT NULL,
    parent_id text,
    source_hash text NOT NULL,
    payload jsonb NOT NULL,
    PRIMARY KEY (doc_id, chunk_id)
);
CREATE TABLE IF NOT EXISTS public.rag_embeddings (
    doc_id text NOT NULL,
    chunk_id text NOT NULL,
    model_key text NOT NULL,
    source_hash text NOT NULL,
    segment_index integer NOT NULL CHECK (segment_index >= 0),
    segment_text text NOT NULL,
    embedding vector(2048) NOT NULL,
    PRIMARY KEY (doc_id, chunk_id, model_key, source_hash, segment_index),
    FOREIGN KEY (doc_id, chunk_id) REFERENCES public.rag_chunks(doc_id, chunk_id)
);
"""

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

def load_source(source):
    seen = set()
    docs, chunks = [], []
    for file in sorted(source.glob("*_hierarchical.jsonl")):
        relation = file.with_name(file.name.replace("_hierarchical.jsonl", "_parent_child_relationships.json"))
        rel = json.loads(relation.read_text(encoding="utf-8-sig"))
        doc_id = str(rel["doc_id"])
        docs.append((doc_id, rel["doc_name"], file.name, rel))
        before = len(chunks)
        for line in file.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (str(row["doc_id"]), str(row["chunk_id"]))
            if key[0] != doc_id or key in seen:
                raise ValueError(f"Inconsistent or duplicated row {key}")
            seen.add(key)
            node = rel["nodes"][key[1]]
            parent = node.get("parent_id")
            chunks.append((key[0], key[1], row["chunk_type"],
                           None if parent is None else str(parent), digest(row), row))
        if len(chunks) == before:
            raise ValueError(f"Empty document snapshot: {file.name}")
    if not chunks:
        raise ValueError("No hierarchical JSONL records found")
    return docs, chunks

def searchable_text(row):
    parts = [str(row.get("section_title") or ""), str(row.get("text") or "")]
    if row.get("Table"):
        soup = BeautifulSoup(row["Table"], "html.parser")
        table_rows = [" | ".join(c.get_text(" ", strip=True) for c in r.find_all(["th","td"]))
                      for r in soup.find_all("tr")]
        parts.append("Tables:\n" + ("\n".join(table_rows) if table_rows else soup.get_text(" ", strip=True)))
    descriptions = row.get("Images Description") or []
    if isinstance(descriptions, str):
        descriptions = [descriptions]
    if descriptions:
        parts.append("Image descriptions:\n" + "\n".join(str(x) for x in descriptions))
    return "\n\n".join(part for part in parts if part).strip()

def segments(tokenizer, text, size, overlap):
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if not tokens:
        return
    for start in range(0, len(tokens), size - overlap):
        end = min(start + size, len(tokens))
        yield tokenizer.decode(tokens[start:end], skip_special_tokens=False)
        if end == len(tokens):
            break

def connect():
    pwd = os.environ.get("PGPASSWORD") or os.environ.get("DB_PASSWORD") or getpass.getpass("PostgreSQL password: ")
    return psycopg.connect(host=os.getenv("DB_HOST", "127.0.0.1"),
                           port=os.getenv("DB_PORT", "5432"),
                           dbname=os.getenv("DB_NAME", "rag_system"),
                           user=os.getenv("DB_USER", "postgres"), password=pwd,
                           connect_timeout=5)

def resume_from_sparse(args):
    """Embed only current sparse segments missing their matching dense vector."""
    profile = f"qwen3-vl-embedding-2b:2048:text-last-token:v1:{args.tokens}:{args.overlap}"
    with connect() as conn:
        data_dir = conn.execute("SHOW data_directory").fetchone()[0]
        pending = conn.execute("""
            SELECT s.doc_id,s.chunk_id,s.source_hash,s.segment_index,s.segment_text
            FROM public.rag_sparse_segments s
            JOIN public.rag_chunks c USING (doc_id,chunk_id,source_hash)
            WHERE s.model_key=%s AND NOT EXISTS (
                SELECT 1 FROM public.rag_embeddings e
                WHERE (e.doc_id,e.chunk_id,e.model_key,e.source_hash,e.segment_index)=
                      (s.doc_id,s.chunk_id,s.model_key,s.source_hash,s.segment_index))
            ORDER BY s.doc_id,s.chunk_id,s.segment_index
        """, (profile,)).fetchall()
        conn.commit()
        print(f"Resume plan: {len(pending)} pending dense embeddings", flush=True)
        if not pending:
            return
        from services.embeddings.qwen3_vl.model import QwenTextEmbedder
        embedder = QwenTextEmbedder(args.model, args.device)
        for i, (doc,chunk,sha,idx,segment) in enumerate(pending,1):
            if shutil.disk_usage(data_dir).free < 256 * 1024**2:
                raise RuntimeError("PostgreSQL disk has less than 256 MiB free; stopping safely")
            vec = embedder.embed(segment)
            if not all(math.isfinite(v) for v in vec):
                raise ValueError(f"Non-finite embedding {doc}/{chunk}/{idx}")
            literal = "[" + ",".join(format(v,".9g") for v in vec) + "]"
            conn.execute("""INSERT INTO public.rag_embeddings
                (doc_id,chunk_id,model_key,source_hash,segment_index,segment_text,embedding)
                VALUES (%s,%s,%s,%s,%s,%s,%s::vector) ON CONFLICT DO NOTHING""",
                (doc,chunk,profile,sha,idx,segment,literal))
            conn.commit()
            if i == 1 or i % 10 == 0 or i == len(pending):
                print(f"Committed {i}/{len(pending)} pending embeddings", flush=True)
        print("Dense resume complete", flush=True)

def reconcile_removed_chunks(conn, docs, chunks):
    """Remove stale chunks only for documents included in this input snapshot."""
    doc_ids = [doc[0] for doc in docs]
    conn.execute("""
        CREATE TEMP TABLE removed_rag_chunks ON COMMIT DROP AS
        SELECT c.doc_id, c.chunk_id
        FROM public.rag_chunks c
        WHERE c.doc_id = ANY(%s::text[])
          AND NOT EXISTS (
            SELECT 1 FROM jsonb_to_recordset(%s::jsonb) AS s(doc_id text, chunk_id text)
            WHERE (s.doc_id, s.chunk_id) = (c.doc_id, c.chunk_id)
          )
    """, (doc_ids, Jsonb([{"doc_id": row[0], "chunk_id": row[1]} for row in chunks])))
    conn.execute("""
        DELETE FROM public.rag_embeddings e USING removed_rag_chunks r
        WHERE (e.doc_id, e.chunk_id) = (r.doc_id, r.chunk_id)
    """)
    if conn.execute("SELECT to_regclass('public.rag_sparse_segments')").fetchone()[0]:
        conn.execute("""
            DELETE FROM public.rag_sparse_segments s USING removed_rag_chunks r
            WHERE (s.doc_id, s.chunk_id) = (r.doc_id, r.chunk_id)
        """)
    conn.execute("""
        DELETE FROM public.rag_chunks c USING removed_rag_chunks r
        WHERE (c.doc_id, c.chunk_id) = (r.doc_id, r.chunk_id)
    """)
    if conn.execute("SELECT to_regclass('public.rag_image_chunk_map')").fetchone()[0]:
        conn.execute("""
            DELETE FROM public.rag_image_chunk_map m USING public.rag_chunks c
            WHERE (m.doc_id, m.chunk_id) = (c.doc_id, c.chunk_id)
              AND c.doc_id = ANY(%s::text[])
              AND NOT (coalesce(c.payload->'Image id', '[]'::jsonb) ? m.image_id)
        """, (doc_ids,))


def ingest(args):
    docs, chunks = load_source(args.source)
    print(f"Validated {len(docs)} documents, {len(chunks)} chunks", flush=True)
    with connect() as conn:
        conn.execute(SCHEMA)
        with conn.cursor() as cur:
            cur.executemany("""INSERT INTO public.rag_documents VALUES (%s,%s,%s,%s)
                ON CONFLICT(doc_id) DO UPDATE SET doc_name=EXCLUDED.doc_name,
                source_file=EXCLUDED.source_file, relationships=EXCLUDED.relationships""",
                [(a,b,c,Jsonb(d)) for a,b,c,d in docs])
            cur.executemany("""INSERT INTO public.rag_chunks VALUES (%s,%s,%s,%s,%s,%s)
                ON CONFLICT(doc_id,chunk_id) DO UPDATE SET chunk_type=EXCLUDED.chunk_type,
                parent_id=EXCLUDED.parent_id, source_hash=EXCLUDED.source_hash, payload=EXCLUDED.payload""",
                [(a,b,c,d,e,Jsonb(f)) for a,b,c,d,e,f in chunks])
        reconcile_removed_chunks(conn, docs, chunks)
        conn.commit()
        print(f"Stored {len(chunks)} original chunk records and hierarchy", flush=True)
        if args.metadata_only:
            return
        from services.embeddings.qwen3_vl.model import QwenTextEmbedder
        print(f"Loading local Qwen embedding model on {args.device}", flush=True)
        embedder = QwenTextEmbedder(args.model, args.device)
        profile = f"qwen3-vl-embedding-2b:2048:text-last-token:v1:{args.tokens}:{args.overlap}"
        planned = []
        # Child and leaf chunks first; large parents are embedded afterward.
        for doc, chunk, kind, parent, sha, row in sorted(chunks, key=lambda x:x[2]=="parent"):
            for i, segment in enumerate(segments(embedder.tokenizer, searchable_text(row), args.tokens, args.overlap)):
                planned.append((doc,chunk,sha,i,segment))
        existing = set(conn.execute("""SELECT doc_id,chunk_id,source_hash,segment_index
            FROM public.rag_embeddings WHERE model_key=%s""", (profile,)).fetchall())
        conn.commit()
        pending = [x for x in planned if x[:4] not in existing]
        print(f"Embedding plan: {len(planned)} segments; {len(pending)} pending", flush=True)
        for i, (doc,chunk,sha,idx,segment) in enumerate(pending,1):
            vec = embedder.embed(segment)
            if not all(math.isfinite(v) for v in vec):
                raise ValueError(f"Non-finite embedding {doc}/{chunk}/{idx}")
            vec_literal = "[" + ",".join(format(v,".9g") for v in vec) + "]"
            conn.execute("""INSERT INTO public.rag_embeddings
                (doc_id,chunk_id,model_key,source_hash,segment_index,segment_text,embedding)
                VALUES (%s,%s,%s,%s,%s,%s,%s::vector)
                ON CONFLICT DO NOTHING""", (doc,chunk,profile,sha,idx,segment,vec_literal))
            conn.commit()
            if i == 1 or i%10==0 or i==len(pending):
                print(f"Committed {i}/{len(pending)} pending embeddings", flush=True)
        print("Ingestion complete", flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("--resume-from-sparse", action="store_true")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--device", choices=["cuda","cpu"], default="cuda")
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.overlap < args.tokens <= 4096:
        parser.error("Require 0 <= overlap < tokens <= 4096")
    if args.resume_from_sparse:
        if args.metadata_only:
            parser.error("--resume-from-sparse cannot be combined with --metadata-only")
        resume_from_sparse(args)
    else:
        if args.source is None:
            parser.error("source is required unless --resume-from-sparse is used")
        ingest(args)

if __name__ == "__main__":
    main()
