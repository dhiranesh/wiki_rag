"""Image-specific data and index; original text tables are not modified."""
SCHEMA = """
CREATE TABLE IF NOT EXISTS rag_images (
 image_id text PRIMARY KEY, doc_id text NOT NULL REFERENCES rag_documents(doc_id),
 page integer NOT NULL CHECK(page > 0), description text NOT NULL,
 bbox jsonb NOT NULL, pixel_bbox jsonb NOT NULL, source_png text NOT NULL,
 source_hash text NOT NULL, hocr_hash text NOT NULL, crop_hash text NOT NULL,
 width integer NOT NULL CHECK(width > 0), height integer NOT NULL CHECK(height > 0),
 png bytea NOT NULL, UNIQUE(image_id, doc_id), UNIQUE(image_id,crop_hash)
);
CREATE TABLE IF NOT EXISTS rag_image_chunk_map (
 image_id text NOT NULL, doc_id text NOT NULL, chunk_id text NOT NULL,
 PRIMARY KEY(image_id,doc_id,chunk_id),
 FOREIGN KEY(image_id,doc_id) REFERENCES rag_images(image_id,doc_id) ON DELETE CASCADE,
 FOREIGN KEY(doc_id,chunk_id) REFERENCES rag_chunks(doc_id,chunk_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS rag_image_map_chunk_idx ON rag_image_chunk_map(doc_id,chunk_id);
CREATE TABLE IF NOT EXISTS rag_image_embeddings (
 image_id text NOT NULL, crop_hash text NOT NULL, model_key text NOT NULL,
 embedding vector(2048) NOT NULL, PRIMARY KEY(image_id,model_key,crop_hash),
 FOREIGN KEY(image_id,crop_hash) REFERENCES rag_images(image_id,crop_hash) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS rag_image_hnsw ON rag_image_embeddings
 USING hnsw ((embedding::halfvec(2048)) halfvec_cosine_ops);
"""
IMAGE_PROFILE = "qwen3-vl-embedding-2b:2048:image-last-token:v1:262144"

def vector_literal(vector):
    import math
    if len(vector) != 2048 or not all(math.isfinite(x) for x in vector) or not 0.99 <= math.sqrt(sum(x*x for x in vector)) <= 1.01:
        raise ValueError("Expected normalized finite 2048-dimensional image embedding")
    return "[" + ",".join(format(x, ".9g") for x in vector) + "]"
