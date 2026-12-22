"""One resumable CLI: inventory -> crop -> embed -> PostgreSQL transaction per image."""
import argparse
import io
import json
import shutil
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
from .inventory import inventory, resolve, pixel_bbox, sha
from .store import SCHEMA, IMAGE_PROFILE, vector_literal

ROOT = Path(__file__).resolve().parents[3]
SOURCE = Path(r"D:\New folder\CIT_Hackathon_PS03_rag\hierarchical_output")
OCR = SOURCE.parent / "outputs/chandra_ocr_all_pages"

def atomic_replace(temp, target):
    for attempt in range(8):
        try:
            temp.replace(target)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.1 * (attempt + 1))

def crop(record, output, *, allow_source_blank=False):
    from PIL import Image
    if record.get("hocr_archive"):
        with ZipFile(record["hocr_archive"]) as archive:
            hocr_bytes = archive.read(record["hocr_member"])
    else:
        hocr_bytes = Path(record["hocr"]).read_bytes()
    if sha(hocr_bytes) != record["hocr_hash"]:
        raise ValueError("hOCR changed during ingestion")
    raw = Path(record["page_png"]).read_bytes()
    with Image.open(io.BytesIO(raw)) as page:
        box = pixel_bbox(record["bbox"], *page.size)
        image = page.convert("RGB").crop(box)
    # Integer variance avoids floating-point cancellation on solid channels.
    histogram = image.histogram()
    n = image.width * image.height
    def variance_numerator(channel):
        counts = histogram[channel*256:(channel+1)*256]
        return n * sum(i*i*c for i,c in enumerate(counts)) - sum(i*c for i,c in enumerate(counts))**2
    source_blank = allow_source_blank and record["description"].casefold().startswith("a blank page")
    if min(image.size) < 8 or (not source_blank and max(variance_numerator(c) for c in range(3)) < n*n):
        raise ValueError("Tiny or blank crop requires review")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    data = buf.getvalue()
    path = output / record["doc_id"] / (record["image_id"] + ".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_bytes(data)
    atomic_replace(temp, path)
    record.update(pixel_bbox=box, source_hash=sha(raw), crop_hash=sha(data),
                  width=image.width, height=image.height, crop_path=str(path))
    return image, data

def connect(config):
    import psycopg
    return psycopg.connect(host=config.db_host, port=config.db_port, dbname=config.db_name,
                           user=config.db_user, password=config.db_password, connect_timeout=5)

def persist(conn, r, data, vector):
    from psycopg.types.json import Jsonb
    with conn.transaction():
        # Image changes invalidate old vectors; the whole replacement is atomic.
        conn.execute("DELETE FROM rag_image_embeddings WHERE image_id=%s AND crop_hash<>%s",
                     (r["image_id"], r["crop_hash"]))
        conn.execute("""INSERT INTO rag_images VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
          ON CONFLICT(image_id) DO UPDATE SET page=excluded.page, description=excluded.description,
          bbox=excluded.bbox,pixel_bbox=excluded.pixel_bbox,source_png=excluded.source_png,
          source_hash=excluded.source_hash,hocr_hash=excluded.hocr_hash,crop_hash=excluded.crop_hash,
          width=excluded.width,height=excluded.height,png=excluded.png""",
          (r["image_id"],r["doc_id"],r["page"],r["description"],Jsonb(r["bbox"]),Jsonb(r["pixel_bbox"]),
           r["page_png"],r["source_hash"],r["hocr_hash"],r["crop_hash"],r["width"],r["height"],data))
        conn.execute("DELETE FROM rag_image_chunk_map WHERE image_id=%s", (r["image_id"],))
        with conn.cursor() as cur:
            cur.executemany("INSERT INTO rag_image_chunk_map VALUES (%s,%s,%s)",
                            [(r["image_id"],r["doc_id"],c) for c in r["links"]])
        if vector is not None:
            conn.execute("""INSERT INTO rag_image_embeddings VALUES (%s,%s,%s,%s::vector)
                ON CONFLICT DO NOTHING""", (r["image_id"],r["crop_hash"],IMAGE_PROFILE,vector_literal(vector)))

def check_storage(conn):
    tablespace, data_directory = conn.execute("""
        SELECT pg_tablespace_location(dattablespace), current_setting('data_directory')
        FROM pg_database WHERE datname = current_database()
    """).fetchone()
    for directory in {tablespace or data_directory, data_directory}:
        if shutil.disk_usage(directory).free < 1024**3:
            raise RuntimeError("At least 1 GiB free required on data and WAL drives")


def read_verified_crop(record):
    from PIL import Image
    image_id = record["image_id"]
    data = Path(record["crop_path"]).read_bytes()
    if sha(data) != record["crop_hash"]:
        raise ValueError(f"Crop hash mismatch for {image_id}")
    with Image.open(io.BytesIO(data)) as original:
        if original.format != "PNG" or original.size != (record["width"], record["height"]):
            raise ValueError(f"Crop format or dimensions do not match the manifest for {image_id}")
        return original.convert("RGB"), data


def ingest_manifest(manifest, source, image_id=None):
    from backend.config import get_backend_config
    from services.embeddings.qwen3_vl.model import QwenTextEmbedder

    entries = json.loads(manifest.read_text(encoding="utf-8"))
    records = [record for record in entries if record["status"] in {"cropped", "ingested"}]
    if image_id:
        records = [record for record in records if record["image_id"] == image_id]
    if not records or len({record["image_id"] for record in records}) != len(records):
        raise ValueError("Expected unique image IDs with verified crops in the manifest")
    expected = inventory(source)
    for record in records:
        canonical = expected.get(record["image_id"])
        if canonical is None or any(
            record[key] != canonical[key] for key in ("doc_id", "bbox", "description")
        ) or set(record["links"]) != canonical["links"] or record["page"] not in canonical["pages"]:
            raise ValueError(f"Crop manifest disagrees with hierarchical output for {record['image_id']}")
    print(f"Ingesting {len(records)} verified crops from {manifest}", flush=True)
    cfg = get_backend_config()
    engine = None
    with connect(cfg) as conn:
        conn.autocommit = True
        check_storage(conn)
        conn.execute(SCHEMA)
        for index, record in enumerate(records, start=1):
            image, data = read_verified_crop(record)
            image_key = record["image_id"]
            existing = conn.execute("""
                SELECT 1 FROM rag_image_embeddings
                WHERE image_id = %s AND crop_hash = %s AND model_key = %s
            """, (image_key, record["crop_hash"], IMAGE_PROFILE)).fetchone()
            vector = None
            if not existing:
                if engine is None:
                    engine = QwenTextEmbedder(cfg.embedding_model_path, cfg.embedding_device)
                vector = engine.embed_image(image)
            persist(conn, record, data, vector)
            if len(records) == 1 or index % 10 == 0 or index == len(records):
                print(f"Ingested {index}/{len(records)} crops (latest: {image_key})", flush=True)
    print(f"Linked {sum(len(record['links']) for record in records)} image/chunk pairs", flush=True)


def recover_crops(source, ocr_root, output):
    manifest = output / "manifest.json"
    records = json.loads(manifest.read_text(encoding="utf-8"))
    resolved = {r["image_id"]: r for r in resolve(source, ocr_root, recover_archived=True)}
    for index, current in enumerate(records):
        if current["status"] in {"cropped", "ingested"}:
            continue
        record = resolved.get(current["image_id"])
        if not record or record["status"] != "resolved":
            continue
        try:
            crop(record, output, allow_source_blank=True)
        except (OSError, ValueError) as exc:
            record.update(status="crop_review", error=str(exc))
        else:
            record["status"] = "cropped"
        records[index] = record
    temp = manifest.with_suffix(".tmp")
    temp.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    atomic_replace(temp, manifest)
    print(dict(Counter(record["status"] for record in records)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--ocr-root", type=Path, default=OCR)
    p.add_argument("--output", type=Path, default=ROOT / "storage/images")
    p.add_argument("--mode", choices=["audit","crop","recover","ingest"], default="audit")
    p.add_argument("--image-id", help="Ingest one existing crop from the output manifest")
    p.add_argument("--verified-crops", action="store_true", help="Ingest all verified crops from the output manifest")
    args = p.parse_args()
    if args.image_id or args.verified_crops:
        if args.mode != "ingest":
            p.error("--image-id and --verified-crops require --mode ingest")
        if args.image_id and args.verified_crops:
            p.error("Choose either --image-id or --verified-crops")
        return ingest_manifest(args.output / "manifest.json", args.source, args.image_id)
    if args.mode == "recover":
        return recover_crops(args.source, args.ocr_root, args.output)
    records = list(resolve(args.source, args.ocr_root))
    args.output.mkdir(parents=True, exist_ok=True)
    report = args.output / "manifest.json"
    def checkpoint():
        temp = report.with_suffix(".tmp")
        temp.write_text(json.dumps(records,indent=2,ensure_ascii=False),encoding="utf-8")
        atomic_replace(temp, report)
    checkpoint()
    print(f"Inventory: {len(records)} images, {sum(len(r['links']) for r in records)} links; {Counter(r['status'] for r in records)}",flush=True)
    if args.mode == "audit": return
    conn = engine = None
    try:
        if args.mode == "ingest":
            from backend.config import get_backend_config
            cfg = get_backend_config()
            conn = connect(cfg)
            conn.autocommit = True
            location = conn.execute("""SELECT pg_tablespace_location(dattablespace),current_setting('data_directory')
                 FROM pg_database WHERE datname=current_database()""").fetchone()
            if not (location[0] or location[1]).lower().startswith("d:"):
                raise RuntimeError("Move rag_system database to its D: tablespace before image ingestion")
            for directory in {location[0] or location[1], location[1]}:
                if shutil.disk_usage(directory).free < 1024**3:
                    raise RuntimeError("At least 1 GiB free required on data and WAL drives")
            conn.execute(SCHEMA)
        for r in records:
            if r["status"] != "resolved": continue
            try:
                image, data = crop(r,args.output)
            except (OSError,ValueError) as exc:
                r.update(status="crop_review",error=str(exc))
                checkpoint()
                continue
            r["status"] = "cropped"
            if conn is not None:
                existing = conn.execute("SELECT 1 FROM rag_image_embeddings WHERE image_id=%s AND crop_hash=%s AND model_key=%s",
                    (r["image_id"],r["crop_hash"],IMAGE_PROFILE)).fetchone()
                if not existing:
                    if engine is None:
                        from services.embeddings.qwen3_vl.model import QwenTextEmbedder
                        engine = QwenTextEmbedder(cfg.embedding_model_path,cfg.embedding_device)
                    vector = engine.embed_image(image)
                else:
                    vector = None
                persist(conn,r,data,vector)
                r["status"] = "ingested"
            checkpoint()
            print(r["image_id"],r["status"],flush=True)
    finally:
        checkpoint()
        if conn is not None: conn.close()
    print(Counter(r["status"] for r in records),flush=True)

if __name__ == "__main__":
    main()
