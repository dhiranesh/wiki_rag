# Hierarchical JSONL ingestion with Qwen + pgvector

The ingestion command reads the existing hierarchical JSONL and matching
relationship files without changing them. It stores full original payloads
and parent-child mappings in PostgreSQL. It then generates normalized
2048-dimensional vectors with the local Qwen3-VL-Embedding-2B model.

Run from the repository root (PowerShell):

```powershell
$env:Path = "C:\Program Files\PostgreSQL\18\bin;$env:Path"
python -u -m backend.ingestion.indexing.pgvector_ingest "D:\New folder\CIT_Hackathon_PS03_rag\hierarchical_output"
```

The command prompts for the PostgreSQL password unless DB_PASSWORD or
PGPASSWORD is set in the process. Connection defaults: 127.0.0.1:5432,
rag_system, postgres. Override using DB_HOST, DB_PORT, DB_NAME, DB_USER.

Use --metadata-only to store document/chunk records without loading the model.
Use --tokens and --overlap to control the segment token window (defaults:
1024 and 64). Child/leaf segments are embedded before parent segments.
The original JSONL payload stays intact, including tables and image metadata.
Only the text, parsed table rows, and existing image descriptions are embedded
by this command; it does not infer image crops or create pixel embeddings.

Every successfully embedded segment is committed separately. Running the same
command again skips persisted segments using document/chunk/content hash,
embedding model profile, and segment index. Do not run multiple ingestion
processes for the same source at once.

Tables: public.rag_documents, public.rag_chunks, public.rag_embeddings.
Full 2048-dimensional vectors are stored; no approximate-nearest-neighbor
index is created automatically.

```sql
SELECT count(*) FROM public.rag_documents;
SELECT chunk_type, count(*) FROM public.rag_chunks GROUP BY chunk_type;
SELECT count(*) FROM public.rag_embeddings;
```

## Hybrid retrieval

Build sparse BM25 segments and the dense HNSW index:

```powershell
python -m backend.ingestion.indexing.hybrid_index "D:\New folder\CIT_Hackathon_PS03_rag\hierarchical_output"
python -m backend.retrieval.hybrid_pgvector
```

The sparse index materializes every token segment, even before dense inference
finishes. PostgreSQL's simple lexical configuration provides normalized terms
and positions. BM25 uses term frequency, corpus document frequency and
length normalization (k1=1.2, b=0.75). GIN indexes the lexical term array.
The dense index uses the halfvec(2048) cosine expression with HNSW; full
2048-dimensional vectors remain stored, and shortlisted candidates are
rescored by full-precision cosine distance.

SQL entry points:
- rag_bm25(query_text, model_profile, top_k)
- rag_dense_search(query_embedding, model_profile, top_k)
- rag_hybrid_search(query_text, query_embedding, model_profile, top_k)

Hybrid retrieval combines rank positions using reciprocal rank fusion.
Use the same model and segmentation profile for both indexes:
qwen3-vl-embedding-2b:2048:text-last-token:v1:1024:64.
Dense results remain incomplete while ingestion is running; BM25 is
independent. Raw image pixels are not indexed by this text ingestion run.
