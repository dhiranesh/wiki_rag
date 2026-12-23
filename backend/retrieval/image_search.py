"""Separate visual ANN retrieval and foreign-key traversal into text segments."""
import base64
import binascii
import io
import json
import re
from .connectors import PgvectorRetriever
from backend.ingestion.images.store import IMAGE_PROFILE, vector_literal
from backend.models import RetrievalCandidate

class ImageInputError(ValueError):
    pass

class ImageIndexUnavailable(RuntimeError):
    pass

def decode_image(value):
    from PIL import Image, ImageOps, UnidentifiedImageError
    if len(value) > 14_000_000:
        raise ImageInputError("Image exceeds 10 MiB")
    if value.startswith("data:"):
        header, sep, value = value.partition(",")
        if not sep or header not in {"data:image/png;base64","data:image/jpeg;base64","data:image/webp;base64"}:
            raise ImageInputError("Only PNG, JPEG and WebP base64 data URLs are accepted")
    try:
        raw = base64.b64decode(value, validate=True)
        if len(raw) > 10 * 1024**2:
            raise ImageInputError("Image exceeds 10 MiB")
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in {"PNG","JPEG","WEBP"} or getattr(im,"n_frames",1) != 1:
                raise ImageInputError("Unsupported or animated image")
            if im.width * im.height > 20_000_000 or min(im.size) < 8:
                raise ImageInputError("Image must be at least 8x8 and at most 20 megapixels")
            return ImageOps.exif_transpose(im).convert("RGB")
    except (binascii.Error,UnidentifiedImageError,OSError,Image.DecompressionBombError) as exc:
        raise ImageInputError("Invalid image encoding or content") from exc

class ImageRetriever:
    def __init__(self, config):
        self.db = PgvectorRetriever(config)
        self.config = config

    def original_crop(self, image_id: str) -> bytes | None:
        with self.db._connect() as conn:
            table = conn.execute("SELECT to_regclass('public.rag_images') AS name").fetchone()
            if not table["name"]:
                return None
            row = conn.execute(
                "SELECT png FROM public.rag_images WHERE image_id = %s", (image_id,)
            ).fetchone()
        return bytes(row["png"]) if row else None

    def counts(self):
        with self.db._connect() as conn:
            if not conn.execute("SELECT to_regclass('public.rag_image_embeddings') AS t").fetchone()["t"]:
                return {"images":0,"vectors":0,"links":0,"index_ready":False}
            return dict(conn.execute("""SELECT
               (SELECT count(*) FROM rag_images) AS images,
               (SELECT count(*) FROM rag_image_embeddings WHERE model_key=%s) AS vectors,
               (SELECT count(*) FROM rag_image_chunk_map) AS links,
               COALESCE((SELECT indisvalid AND indisready FROM pg_index
                 WHERE indexrelid=to_regclass('rag_image_hnsw')),false) AS index_ready""",
               (IMAGE_PROFILE,)).fetchone())

    def for_chunks(self, chunks, limit: int, *, question: str = "") -> list[dict]:
        requested = [
            {"doc_id": chunk.doc_id, "chunk_id": chunk.metadata["chunk_id"],
             "citation_id": index, "passage": chunk.document}
            for index, chunk in enumerate(chunks, start=1)
            if chunk.metadata.get("source_image_ids") and "chunk_id" in chunk.metadata
        ]
        if not requested:
            return []
        with self.db._connect() as conn:
            row = conn.execute("SELECT to_regclass('public.rag_image_chunk_map') AS name").fetchone()
            if not row["name"]:
                return []
            references = [m.group(0).lower() for m in re.finditer(
                r"\b(?:chart|figure|fig\.?|table)\s+[a-z0-9]+(?:[.-][a-z0-9]+)+\b",
                question, re.IGNORECASE,
            )]
            return conn.execute("""
                WITH requested AS (
                    SELECT * FROM jsonb_to_recordset(%s::jsonb)
                    AS r(doc_id text, chunk_id text, citation_id int, passage text)
                ), search AS (
                    SELECT %s::text[] AS refs,
                           to_tsquery('english', coalesce(string_agg(quote_literal(term), ' | '), '')) AS query
                    FROM unnest(tsvector_to_array(to_tsvector('english', %s))) AS terms(term)
                )
                SELECT i.image_id, i.doc_id, i.page, i.bbox, i.description, d.source_file,
                       array_agg(DISTINCT r.citation_id ORDER BY r.citation_id) AS linked_citation_ids
                FROM requested r
                JOIN rag_image_chunk_map m USING (doc_id, chunk_id)
                JOIN rag_images i USING (doc_id, image_id)
                JOIN rag_documents d USING (doc_id)
                CROSS JOIN search
                GROUP BY i.image_id, d.source_file
                ORDER BY bool_or(EXISTS (
                             SELECT 1 FROM unnest(search.refs) AS ref(value)
                             WHERE strpos(
                                 ' ' || regexp_replace(lower(i.description), '[^a-z0-9]+', ' ', 'g') || ' ',
                                 ' ' || regexp_replace(ref.value, '[^a-z0-9]+', ' ', 'g') || ' '
                             ) > 0
                         )) DESC,
                         max(ts_rank_cd(to_tsvector('english', i.description), search.query)) DESC,
                         bool_or(length(i.description) > 0 AND
                                  strpos(r.passage, left(i.description, 80)) > 0) DESC,
                         min(r.citation_id), i.page, i.image_id
                LIMIT %s
            """, (json.dumps(requested), references, question, limit)).fetchall()

    def search(self, vector, top_k, text_limit):
        with self.db._connect() as conn:
            hits = conn.execute("""WITH nearest AS MATERIALIZED (
                SELECT e.image_id, e.embedding::halfvec(2048) <=> %s::halfvec(2048) AS distance
                FROM rag_image_embeddings e WHERE e.model_key=%s
                  AND EXISTS (SELECT 1 FROM rag_image_chunk_map m WHERE m.image_id = e.image_id)
                ORDER BY e.embedding::halfvec(2048) <=> %s::halfvec(2048) LIMIT %s
              ) SELECT n.*,i.doc_id,i.page,i.bbox,i.description,d.source_file
                FROM nearest n JOIN rag_images i USING(image_id)
                JOIN rag_documents d ON d.doc_id = i.doc_id
                ORDER BY n.distance,n.image_id""",
                (vector_literal(vector),IMAGE_PROFILE,vector_literal(vector),top_k)).fetchall()
            if not hits:
                raise ImageIndexUnavailable("Image embeddings have not been ingested")
            # Each linked chunk supplies its most relevant available text segment,
            # preferring segments containing the actual image description.
            ids = [h["image_id"] for h in hits]
            rows = conn.execute("""WITH linked AS (
                SELECT m.doc_id,m.chunk_id,array_agg(m.image_id ORDER BY m.image_id) AS image_ids,
                       min(array_position(%s::text[],m.image_id)) AS image_rank
                FROM rag_image_chunk_map m WHERE m.image_id=ANY(%s::text[])
                GROUP BY m.doc_id,m.chunk_id
              ) SELECT l.*,d.doc_name,d.source_file,c.chunk_type,c.parent_id,
                     c.payload->'page_number' AS page_numbers,c.payload->>'section_title' AS section_title,
                     s.segment_index,s.segment_text
                FROM linked l JOIN rag_chunks c USING(doc_id,chunk_id)
                JOIN rag_documents d USING(doc_id)
                JOIN LATERAL (
                   SELECT s.segment_index,s.segment_text FROM rag_embeddings s
                   WHERE s.doc_id=c.doc_id AND s.chunk_id=c.chunk_id AND s.source_hash=c.source_hash AND s.model_key=%s
                   ORDER BY EXISTS(SELECT 1 FROM rag_images i WHERE i.image_id=ANY(l.image_ids)
                         AND length(i.description)>0 AND strpos(s.segment_text,left(i.description,80))>0) DESC,
                         s.segment_index LIMIT 1
                ) s ON true
                ORDER BY l.image_rank,CASE c.chunk_type WHEN 'parent' THEN 1 ELSE 0 END,l.doc_id,l.chunk_id LIMIT %s""",
                (ids,ids,self.config.embedding_profile,text_limit)).fetchall()
        if not rows:
            raise ImageIndexUnavailable("Image hits have no current mapped text segments")
        candidates = []
        for rank,row in enumerate(rows,1):
            meta = {k:row[k] for k in ("doc_id","chunk_id","segment_index","doc_name","source_file",
                    "chunk_type","parent_id","page_numbers","section_title","image_ids","image_rank")}
            candidates.append(RetrievalCandidate(
                id=json.dumps([row["doc_id"],row["chunk_id"],row["segment_index"]],separators=(",",":")),
                document=row["segment_text"],doc_id=row["doc_id"],source_file=row["source_file"],
                chunk_index=int(row["chunk_id"]) if row["chunk_id"].isdigit() else row["segment_index"],
                vector_score=0,hybrid_score=1/(60+rank),metadata=meta))
        return [{**dict(h),"similarity":1-float(h["distance"])} for h in hits],candidates
