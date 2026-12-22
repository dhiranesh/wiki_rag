"""Resolve hierarchical image IDs against the exact Chandra source pages."""
import hashlib
import json
import re
from contextlib import ExitStack
from html.parser import HTMLParser
from pathlib import Path
from zipfile import ZipFile

LABELS = {"image", "figure", "diagram", "chart", "map"}

def sha(data):
    return hashlib.sha256(data).hexdigest()

class VisualParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.boxes = set()
        self.inline_images = set()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        try:
            box = tuple(map(int, a["data-bbox"].split()))
        except (KeyError, ValueError):
            return
        if len(box) != 4:
            return
        if (a.get("data-label") or "").lower() in LABELS:
            self.boxes.add(box)
        if tag == "img" and a.get("alt"):
            self.inline_images.add((box, " ".join(a["alt"].split()).casefold()))

def inventory(source):
    result = {}
    for path in sorted(Path(source).glob("*_hierarchical.jsonl")):
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            ids, boxes, descriptions = (r.get(k) or [] for k in
                ("Image id", "Bounding box coordinates for images", "Images Description"))
            if not len(ids) == len(boxes) == len(descriptions):
                raise ValueError(f"Invalid parallel image fields: {path.name}")
            for ident, box, desc in zip(ids, boxes, descriptions):
                doc = str(r["doc_id"])
                if not re.fullmatch(r"[A-Za-z0-9_-]+", ident) or not re.fullmatch(r"[A-Za-z0-9_-]+", doc):
                    raise ValueError("Invalid image or document identifier")
                if len(box) != 4 or not all(isinstance(n, int) for n in box) or not (
                        0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000):
                    raise ValueError(f"Invalid bbox for {ident}")
                pages = set(map(int, r["page_number"]))
                entry = result.setdefault(ident, dict(image_id=ident, doc_id=doc, bbox=box,
                    description=desc, pages=pages.copy(), links=set()))
                if (entry["doc_id"], entry["bbox"], entry["description"]) != (doc, box, desc):
                    raise ValueError(f"Conflicting repeated image {ident}")
                entry["pages"] &= pages
                entry["links"].add(str(r["chunk_id"]))
    if not result:
        raise ValueError("No image references found")
    return result

def resolve(source, ocr_root, *, recover_archived=False):
    source, ocr_root = Path(source), Path(ocr_root)
    entries = inventory(source)
    doc_manifest = json.loads((source / "hocr_chunk_manifest.json").read_text(encoding="utf-8-sig"))
    pages = {}
    for d in doc_manifest.values():
        stem = d["source"].split("\\")[-1].rsplit(" (", 1)[0]
        if Path(stem).name != stem:
            raise ValueError("Invalid source folder")
        with ExitStack() as stack:
            archives = []
            if recover_archived:
                folder = ocr_root / "hocr"
                paths = [folder / f"{stem}.zip", *sorted(folder.glob(f"{stem} (*).zip"))]
                for path in paths:
                    if path.is_file():
                        archive = stack.enter_context(ZipFile(path))
                        archives.append((path, archive, {Path(n).name: n for n in archive.namelist()}))
            for f in d["source_files"]:
                name = f["name"]
                m = re.fullmatch(r"page_(\d+)\.hocr\.html", name)
                if not m:
                    continue
                page = int(m[1])
                hocr = ocr_root / "hocr" / stem / name
                png = ocr_root / "images" / stem / f"page_{page:04d}.png"
                if not png.is_file():
                    continue
                data = hocr.read_bytes() if hocr.is_file() else None
                expected = f["sha256"].lower()
                origin = {"hocr": str(hocr)}
                if data is None or not sha(data).startswith(expected):
                    for path, archive, entries_by_name in archives:
                        member = entries_by_name.get(name)
                        if member is not None:
                            archived = archive.read(member)
                            if sha(archived).startswith(expected):
                                data = archived
                                origin.update(hocr_archive=str(path), hocr_member=member)
                                break
                if data is None:
                    continue
                digest = sha(data)
                parser = VisualParser()
                parser.feed(data.decode("utf-8-sig"))
                pages[(d["doc_id"], page)] = (
                    png, origin, digest, digest.startswith(expected), parser.boxes, parser.inline_images
                )
    for ident, e in sorted(entries.items()):
        box = tuple(e["bbox"])
        description = " ".join(e["description"].split()).casefold()
        found = [(p, pages[(e["doc_id"],p)]) for p in sorted(e["pages"])
                 if (e["doc_id"],p) in pages and (
                     box in pages[(e["doc_id"],p)][4]
                     or (box, description) in pages[(e["doc_id"],p)][5]
                 )]
        record = {**e, "pages": sorted(e["pages"]), "links": sorted(e["links"])}
        if len(found) != 1:
            record.update(status="unresolved", candidate_pages=[p for p,_ in found])
        else:
            page, (png,origin,digest,valid,_,_) = found[0]
            record.update(status="resolved" if valid else "changed_hocr", page=page,
                          page_png=str(png), hocr_hash=digest, **origin)
        yield record

def pixel_bbox(box, width, height):
    x1,y1,x2,y2 = box
    return (x1*width//1000, y1*height//1000,
            (x2*width+999)//1000, (y2*height+999)//1000)
