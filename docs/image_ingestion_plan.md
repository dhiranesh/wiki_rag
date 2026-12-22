# Separate image vector ingestion and retrieval plan

## Source audit

Source: `D:\New folder\CIT_Hackathon_PS03_rag\hierarchical_output`.
Image IDs, descriptions and bounding boxes are read directly from the ten
hierarchical JSONL files. The existing ingestion manifest also reports 400
unique images. No crops or image vectors have been inserted by this audit.

| Document | Total chunks | Image chunks | Unique image IDs | Image-to-chunk links |
|---|---:|---:|---:|---:|
| Annexure scanned | 16 | 0 | 0 | 0 |
| CAG Vivad Se Vishwas | 102 | 16 | 12 | 29 |
| CAG unexplained transactions | 65 | 14 | 10 | 22 |
| CAG Sikkim state finances 2024–25 | 129 | 46 | 62 | 185 |
| ES 2023–24 money prices | 82 | 39 | 50 | 121 |
| ES 2023–24 state economy external | 75 | 49 | 108 | 240 |
| ES 2024–25 money prices | 57 | 24 | 37 | 86 |
| ES 2024–25 state economy external | 66 | 45 | 69 | 162 |
| Kerala budget in brief 2026–27 | 46 | 30 | 51 | 102 |
| Kerala budget speech 2026–27 | 198 | 2 | 1 | 2 |
| **Total** | **836** | **265** | **400** | **949** |

All 949 references have structurally valid bounding boxes and descriptions with
no conflicting coordinates or description for a repeated image ID. Only 36
images have at least one single-page chunk reference. Match exact visual hOCR
bounding boxes to the intersection of associated chunk page numbers. Audit of
the available `outputs/chandra_ocr_all_pages/hocr` and `images` sources found
335 unique matching visual locations with page PNGs. For 310 of these the hOCR
hash matched the recorded manifest; 25 had changed hashes and require validation.
Another 65 have no unique visual match. In total 90 require reconciliation before
cropping. Across all source pages, 179 hOCR checksums differ from the manifest.
An exact bbox and hash match is a strong candidate, not a visual inspection.

## Phase 1 — Resolve exact image locations

1. Build an inventory keyed by existing `Image id`, not by each copied reference.
2. Map manifest document names to source PDF/hOCR directories.
3. Parse each hOCR visual element (`Image`, `Figure`, `Diagram`, `Chart`, `Map`)
   for its page number, normalized bbox, label and description. Match bbox plus
   the description and page constraints. Use the original manifest checksums.
4. Reconcile changed/ambiguous records against source PDF/page PNG and canonical
   hOCR. Quarantine unresolved IDs; never guess the page from chunk page ranges.
5. Save an auditable image manifest with resolved page, hOCR hash, PNG hash,
   normalized bbox, source dimensions, match method and validation status.

## Phase 2 — Crop and validate images

Use the existing rendered source page PNGs at
`D:\New folder\CIT_Hackathon_PS03_rag\outputs\chandra_ocr_all_pages\images`
instead of re-rendering at an unknown scale. The Chandra coordinate system is
0..1000. For page size W×H, convert to integer crop coordinates using
floor(x1×W/1000), floor(y1×H/1000), ceil(x2×W/1000), ceil(y2×H/1000).
Reject invalid or out-of-bounds crops; verify on representative visual samples.
Save lossless crops under `storage/images/<doc_id>/<image_id>.png` and compute
their SHA256. Preserve existing IDs and map all parent/child references to the
one crop. Detect blank/low-content visuals and mark them for review, rather than
silently deleting IDs. Target: 400 validated assets, 949 distinct links.

## Phase 3 — PostgreSQL image layer (separate tables, same database)

Keep the existing 2,433 text vectors in `rag_embeddings` and sparse BM25 in
`rag_sparse_segments` untouched. Add:

- `rag_images`: image_id primary key; doc_id FK; source PDF/page; visual type;
  description; normalized and pixel bbox; page and crop dimensions; PNG bytes
  (`bytea`); crop hash; hOCR/image source hashes; verification status. Require
  unique (image_id, doc_id) for same-document mapping.
- `rag_image_chunk_map`: (image_id, doc_id, chunk_id) primary key; composite FK
  (image_id, doc_id) to `rag_images` and (doc_id, chunk_id) to `rag_chunks`.
  Expected 949 distinct links if all IDs validate.
- `rag_image_embeddings`: (image_id, model_key, crop_hash) primary key; FK to
  image record; vector(2048) subject to verification of image adapter output;
  index only active/current crop/profile, halfvec cosine HNSW.

Preflight estimated crop bytes and database/WAL headroom before storing PNG
bytes: PostgreSQL currently resides on C: and disk space has been constrained.
If insufficient, obtain approval for a database storage/tablespace migration or
store file paths instead of bytea. Do not move database files automatically.

## Phase 4 — Image-only Qwen embedding

Use the existing local Qwen3-VL-Embedding-2B checkpoint and its bundled visual
processor implementation. The current `QwenTextEmbedder` accepts text only;
implement and test a separate `QwenImageEmbedder` that accepts cropped PNGs and
returns finite, normalized image vectors. Configure and verify a fixed image
preprocessing/pooling profile, use the same profile for database and query
images, and never change existing text vectors. Process images in a resumable
job, one crop per image ID and one active vector per image profile/crop hash.
Use bounded GPU memory and commit checkpoints. Target 400 image vectors after
all 400 assets validate; do not inject placeholder vectors for unresolved IDs.

## Phase 5 — Image retrieval and text evidence mapping

New image query route uses a validated uploaded image (size/type limits),
the Qwen image embedder, and HNSW cosine search on `rag_image_embeddings`.
Return image IDs, image scores, source page, bounding boxes, cropped bytes or
authorized image references. Map selected IDs through `rag_image_chunk_map`
to existing `rag_chunks` and its corresponding `rag_embeddings` segments.
If a textual question accompanies the image, use existing preprocessing and
text HNSW/BM25 to retrieve relevant supporting text, then merge by image-linked
chunk IDs. The text cross-encoder only scores text passages, descriptions,
and text queries; do not send raw images to it. Do not mix image and text vector
scores directly without validated compatible representations and calibration.

Proposed modules: `backend/ingestion/images/{inventory,resolve,crop,store}.py`,
`services/embeddings/qwen3_vl/image_model.py`,
`backend/retrieval/image_search.py`, and a separate image query API adapter.

## Acceptance criteria

- 400 unique image inventory entries, 949 distinct source image/chunk links.
- No unresolved image silently cropped or embedded; all 400 validated before
  declaring complete. 400 active image vectors with correct model profile.
- Valid image index and foreign keys, original text/BM25 counts unchanged.
- Repeated ingestion does not duplicate crops, links, or embeddings.
- Test image retrieval against known image IDs; verify exact source page and
  crop visually, and evaluate top-K retrieval with ground truth.
- No remote inference, external telemetry, or full model run required for
  offline inventory and schema tests. Verify live image embedding separately.
