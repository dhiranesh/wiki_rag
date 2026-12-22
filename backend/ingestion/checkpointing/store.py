"""Durable document cache, checkpoints and synchronized output projections."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from bs4 import BeautifulSoup
from PIL import Image
from services.ocr.chandra.client import png_bytes
from backend.ingestion.extraction.layout import parse_layout, validate_bbox, escape, label_key, HEADER_LABELS, MARGIN_LABELS
from backend.ingestion.extraction import toc

SCHEMA = 1
INDEX_HEADER = "| Image ID / Filename | Page number | Bounding box |\n| --- | --- | --- |\n"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".write-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data.encode("utf-8") if isinstance(data, str) else data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, obj):
    atomic(path, json.dumps(obj, ensure_ascii=False, indent=2))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def page_id(page):
    return f"p{page:06d}"


class DocumentStore:
    def __init__(self, output, doc_id, fingerprint, total, config, checkpoint_root=None):
        self.id = doc_id
        self.total = total
        self.output = output / doc_id
        self.cache = (checkpoint_root if checkpoint_root is not None else output / ".checkpoints") / doc_id
        self.state_path = self.cache / "state.json"
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "images").mkdir(exist_ok=True)
        self.cache.mkdir(parents=True, exist_ok=True)
        identity = {"schema": SCHEMA, "document_id": doc_id, "sha256": fingerprint,
                    "total": total, "config": config}
        if self.state_path.exists():
            self.state = read_json(self.state_path)
            if self.state["identity"] != identity:
                raise ValueError("Checkpoint identity/config changed; choose a fresh output root")
        else:
            self.state = {"identity": identity, "processed": 0, "complete": False,
                          "toc": toc.empty_state()}
            write_json(self.state_path, self.state)

    def paths(self, page):
        base = self.cache / page_id(page)
        return base.with_suffix(".png"), base.with_suffix(".raw.json"), base.with_suffix(".page.json")

    def cached(self, page):
        image_path, raw_path, _ = self.paths(page)
        if not raw_path.exists():
            return False
        meta = read_json(raw_path)
        if not image_path.is_file() or file_digest(image_path) != meta["image_sha256"]:
            raise ValueError(f"Corrupt successful page cache: {page}")
        if meta["page"] != page or meta["finish_reason"] != "stop":
            raise ValueError(f"Invalid cached response: {page}")
        return True

    def obtain(self, page, image, is_scan, backend, prompt):
        image_path, raw_path, _ = self.paths(page)
        if self.cached(page):
            return
        data = png_bytes(image)
        atomic(image_path, data)
        # Only this call performs model generation.
        result = backend.infer(data, prompt)
        write_json(raw_path, {"page": page, "width": image.width, "height": image.height,
                              "image_sha256": digest(data), "scan": is_scan, **result})

    def record(self, page):
        return read_json(self.paths(page)[2])

    def prepare(self, page):
        image_path, raw_path, record_path = self.paths(page)
        if not self.cached(page):
            raise ValueError(f"No valid OCR cache for page {page}")
        meta = read_json(raw_path)
        with Image.open(image_path) as loaded:
            image = loaded.convert("RGB")
        width, height = image.size
        if (width, height) != (meta["width"], meta["height"]):
            raise ValueError("Cached page dimensions changed")
        blocks = parse_layout(meta["raw"], page, width, height)
        visuals = []
        for block in blocks:
            if block.visual:
                visuals.append({"id": block.id, "filename": block.id + ".png",
                                "page": page, "bbox": list(block.bbox)})
        if meta["scan"]:
            identifier = page_id(page) + "_scan"
            visuals.append({"id": identifier, "filename": identifier + ".png",
                            "page": page, "bbox": [0, 0, width, height]})
        for visual in visuals:
            validate_bbox(visual["bbox"], width, height)
            atomic(self.output / "images" / visual["filename"], png_bytes(image.crop(visual["bbox"])))
        record = {"page": page, "width": width, "height": height,
                  "blocks": [block.record() for block in blocks], "visuals": visuals}
        write_json(record_path, record)
        return blocks

    def commit(self, page):
        if page != self.state["processed"] + 1:
            raise ValueError("Out-of-order page commit")
        blocks = self.prepare(page)
        toc.update(self.state["toc"], blocks, page)
        self.state["processed"] = page
        # State is the transaction boundary. Final projections are recoverable
        # from committed page caches if interrupted between file replacements.
        write_json(self.state_path, self.state)
        self.publish()

    def page_html(self, record, headings):
        page, width, height = record["page"], record["width"], record["height"]
        pid = page_id(page)
        out = [f'<div class="ocr_page" id="{pid}" data-page="{page}" data-width="{width}" '
               f'data-height="{height}" title="bbox 0 0 {width} {height}; ppageno {page - 1}">']
        visuals = {v["id"]: v for v in record["visuals"]}
        for block in record["blocks"]:
            identifier = block["id"]
            key = label_key(block["label"])
            cls = "ocr_carea"
            if key in HEADER_LABELS:
                cls = "ocr_carea ocr_heading"
            elif key == "table":
                cls = "ocr_carea ocr_table"
            elif key in MARGIN_LABELS:
                cls = "ocr_carea ocr_margin"
            elif identifier in visuals:
                cls = "ocr_carea ocr_photo"
            box = " ".join(map(str, block["bbox"]))
            extra = ""
            if identifier in headings:
                h = headings[identifier]
                extra += f' data-heading-level="{h["level"]}" data-heading-parent="{escape(h["parent"] or "")}"'
            if identifier in visuals:
                extra += f' data-visual-id="{identifier}" data-image="images/{identifier}.png"'
            out.append(f'<div class="{cls}" id="{identifier}" data-label="{escape(block["label"])}" '
                       f'data-page="{page}" title="bbox {box}"{extra}>{block["content"]}')
            if identifier in visuals:
                out.append(f'<img src="images/{identifier}.png" alt="" />')
            out.append("</div>")
        scan = visuals.get(pid + "_scan")
        if scan:
            identifier = scan["id"]
            out.append(f'<div class="ocr_photo" id="{identifier}" data-page="{page}" '
                       f'data-visual-id="{identifier}" data-image="images/{identifier}.png" '
                       f'title="bbox 0 0 {width} {height}"><img src="images/{identifier}.png" alt="" /></div>')
        out.append("</div>")
        return "\n".join(out) + "\n"

    def projections(self):
        entries = self.state["toc"]["entries"]
        headings = {entry["id"]: entry for entry in entries}
        for entry in entries:
            headings.update({identifier: entry for identifier in entry["repeated_ids"]})
        hocr = ['<!doctype html>\n<html><head><meta charset="utf-8">',
                '<meta name="ocr-system" content="Chandra OCR 2">',
                '<meta name="ocr-capabilities" content="ocr_page ocr_carea ocr_photo">',
                f'<title>{self.id}</title></head><body data-document-id="{self.id}">']
        rows = [INDEX_HEADER.rstrip("\n")]
        for page in range(1, self.state["processed"] + 1):
            record = self.record(page)
            hocr.append(self.page_html(record, headings))
            for visual in record["visuals"]:
                box = ", ".join(map(str, visual["bbox"]))
                rows.append(f'| {visual["filename"]} | {page} | ({box}) |')
        hocr.append("</body></html>")
        return {"document.hocr": "\n".join(hocr) + "\n",
                "toc.md": toc.render(self.state["toc"], self.id),
                "visual_index.md": "\n".join(rows) + "\n"}

    def publish(self):
        for name, content in self.projections().items():
            atomic(self.output / name, content)

    def recover_projections(self):
        # Repair missing crops from already cached native page results; no OCR.
        for page in range(1, self.state["processed"] + 1):
            record = self.record(page)
            if any(not (self.output / "images" / v["filename"]).is_file()
                   for v in record["visuals"]):
                self.prepare(page)
        self.publish()

    def validate(self):
        if self.state["processed"] != self.total:
            raise ValueError("Not every page has been processed")
        for name, expected in self.projections().items():
            if (self.output / name).read_text(encoding="utf-8") != expected:
                raise ValueError(f"Projection mismatch: {name}")
        soup = BeautifulSoup((self.output / "document.hocr").read_text(encoding="utf-8"), "html.parser")
        pages = soup.select(".ocr_page")
        if [p["id"] for p in pages] != [page_id(p) for p in range(1, self.total + 1)]:
            raise ValueError("hOCR page sequence mismatch")
        ids = [n["id"] for n in soup.find_all(id=True)]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate hOCR IDs")
        entries = {}
        for entry in self.state["toc"]["entries"]:
            element = soup.find(id=entry["id"])
            if element is None or label_key(element["data-label"]) not in HEADER_LABELS:
                raise ValueError("TOC heading has no native heading anchor")
            if int(element["data-page"]) != entry["start"] or not (1 <= entry["start"] <= entry["end"] <= self.total):
                raise ValueError("TOC page boundary mismatch")
            if entry["parent"]:
                parent = entries.get(entry["parent"])
                if not parent or not (parent["level"] < entry["level"] and
                        parent["start"] <= entry["start"] <= entry["end"] <= parent["end"]):
                    raise ValueError("Invalid TOC parent")
            entries[entry["id"]] = entry
            for identifier in entry["repeated_ids"]:
                repeated = soup.find(id=identifier)
                if repeated is None or label_key(repeated["data-label"]) not in HEADER_LABELS:
                    raise ValueError("Repeated heading has no native anchor")
        for row, _ in toc.printed_matches(self.state["toc"]):
            source = soup.find(id=row["source"])
            if source is None or label_key(source["data-label"]) != "table-of-contents":
                raise ValueError("Printed TOC evidence has no native anchor")
        expected_files = set()
        for page in range(1, self.total + 1):
            record = self.record(page)
            if record["page"] != page:
                raise ValueError("Page record mismatch")
            if not self.cached(page):
                raise ValueError("Missing raw cache")
            image_path, raw_path, _ = self.paths(page)
            raw = read_json(raw_path)
            native = parse_layout(raw["raw"], page, record["width"], record["height"])
            if json.loads(json.dumps([b.record() for b in native])) != record["blocks"]:
                raise ValueError("Block record differs from authoritative OCR")
            expected_visuals = {b.id for b in native if b.visual}
            if raw["scan"]:
                expected_visuals.add(page_id(page) + "_scan")
            if expected_visuals != {v["id"] for v in record["visuals"]}:
                raise ValueError("Visual region evidence mismatch")
            with Image.open(image_path) as source:
                for visual in record["visuals"]:
                    box = visual["bbox"]
                    validate_bbox(box, source.width, source.height)
                    if visual["filename"] in expected_files or visual["page"] != page:
                        raise ValueError("Duplicate or misassigned visual")
                    expected_files.add(visual["filename"])
                    node = soup.find(id=visual["id"])
                    ref = "images/" + visual["filename"]
                    if (not node or node["data-visual-id"] != visual["id"] or
                        node["data-page"] != str(page) or node["data-image"] != ref or
                        node["title"] != "bbox " + " ".join(map(str, box)) or
                        not node.find("img", src=ref)):
                        raise ValueError("Visual hOCR reference mismatch")
                    with Image.open(self.output / ref) as crop:
                        expected = source.convert("RGB").crop(box)
                        if crop.size != expected.size or crop.convert("RGB").tobytes() != expected.tobytes():
                            raise ValueError("Crop differs from OCR page pixels")
        if expected_files != {p.name for p in (self.output / "images").iterdir() if p.is_file()}:
            raise ValueError("Unexpected or missing image files")

    def finish(self):
        toc.close(self.state["toc"], self.total)
        self.publish()
        self.validate()
        self.state["complete"] = True
        write_json(self.state_path, self.state)


