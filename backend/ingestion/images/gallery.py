"""Build a local review gallery from the crop manifest, without writing to PostgreSQL."""
import argparse
import html
import json
from collections import Counter
from pathlib import Path
from PIL import Image
from .inventory import pixel_bbox

def esc(value):
    return html.escape(str(value), quote=True)

def build(root, source):
    root = Path(root).resolve()
    records = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    docs = json.loads((Path(source)/"hocr_chunk_manifest.json").read_text(encoding="utf-8-sig"))
    doc_names = {d["doc_id"]: k.replace("_combined","").replace("_"," ") for k,d in docs.items()}
    preview_dir = root/"gallery_pages"
    preview_dir.mkdir(exist_ok=True)
    review_dir = root/"review_crops"
    review_dir.mkdir(exist_ok=True)
    page_cache = {}
    cards = []
    counts = Counter(r["status"] for r in records)
    for r in records:
        status = r["status"]
        ident = r["image_id"]
        doc = doc_names.get(r["doc_id"],r["doc_id"])
        bbox = r["bbox"]
        images = ""
        pixels = r.get("pixel_bbox")
        if r.get("page_png") and Path(r["page_png"]).is_file():
            key = (r["doc_id"],r["page"])
            if key not in page_cache:
                page_path = preview_dir/f"{key[0]}_p{key[1]:04}.jpg"
                with Image.open(r["page_png"]) as src:
                    width,height = src.size
                    page = src.convert("RGB")
                    page.thumbnail((420,590))
                    page.save(page_path,quality=87)
                page_cache[key] = (page_path.relative_to(root).as_posix(),width,height)
            rel,width,height = page_cache[key]
            pixels = pixel_bbox(bbox,width,height)
            x1,y1,x2,y2 = bbox
            page_html = f'<div class="pic"><div class="pagelabel">Source page {r["page"]} · bbox</div><div class="page"><img loading="lazy" src="{esc(rel)}" alt="Original page"><span class="outline" style="left:{x1/10}%;top:{y1/10}%;width:{(x2-x1)/10}%;height:{(y2-y1)/10}%"></span></div></div>'
            crop_path = None
            if status == "cropped" and Path(r["crop_path"]).is_file():
                crop_path = Path(r["crop_path"])
            elif status in ("changed_hocr","crop_review"):
                crop_path = review_dir/(ident+".png")
                with Image.open(r["page_png"]) as src:
                    src.convert("RGB").crop(pixels).save(crop_path)
            if crop_path:
                relcrop = crop_path.relative_to(root).as_posix()
                crop_html = f'<div class="pic"><div class="pagelabel">{"Verified-source crop" if status=="cropped" else "Unverified preview"}</div><a href="{esc(relcrop)}" target="_blank"><img class="crop" loading="lazy" src="{esc(relcrop)}" alt="Cropped source image"></a><div class="minor">{pixels[2]-pixels[0]} × {pixels[3]-pixels[1]} px · Click for full crop</div></div>'
                images = f'<div class="visuals">{page_html}{crop_html}</div>'
        if not images:
            images = '<div class="missing">No uniquely matching source page. Crop withheld.</div>'
        labels = {"cropped":"Cropped","changed_hocr":"Review · hOCR changed","crop_review":"Review · crop quality","unresolved":"Unresolved"}
        desc = esc(r.get("description",""))
        cards.append(f'<article data-status="{esc(status)}" data-doc="{esc(r["doc_id"])}" data-search="{esc((ident+" "+doc+" "+str(r.get("description",""))).lower())}"><div class="cardhead"><div><h2>{esc(ident)}</h2><p>{esc(doc)}</p></div><span class="status {esc(status)}">{labels.get(status,status)}</span></div>{images}<dl><dt>Normalized bbox</dt><dd>{esc(bbox)}</dd><dt>Pixel bbox</dt><dd>{esc(list(pixels)) if pixels else "Not resolved"}</dd><dt>Source page</dt><dd>{r.get("page","Unknown")}</dd><dt>Linked chunks</dt><dd>{esc(", ".join(r["links"]))}</dd><dt>Possible pages</dt><dd>{esc(", ".join(map(str,r["pages"])))}</dd></dl><details><summary>Image description</summary><p>{desc}</p></details></article>')
    options = "".join(f'<option value="{esc(k)}">{esc(v)}</option>' for k,v in sorted(doc_names.items(),key=lambda kv:kv[1]))
    head = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RAG image crop gallery</title><style>
    *{box-sizing:border-box}body{margin:0;background:#f4f6fa;color:#17243a;font:15px system-ui,sans-serif}header{background:#fff;border-bottom:1px solid #dbe2ec;padding:24px 4vw;position:sticky;top:0;z-index:5}h1{font-size:25px;margin:0 0 8px}header p{margin:4px 0 14px;color:#52637b}.stats{display:flex;gap:12px;flex-wrap:wrap;margin:10px 0 18px}.stats span{background:#edf2fa;padding:8px 12px;border-radius:8px;font-weight:600}.controls{display:flex;gap:10px;flex-wrap:wrap}input,select{background:#fff;border:1px solid #bfcbd9;border-radius:6px;padding:9px;font:inherit}input{min-width:230px;flex:1}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,490px),1fr));gap:18px;padding:24px 4vw}article{border:1px solid #dbe2ec;border-radius:12px;background:#fff;padding:16px;min-width:0}article[hidden]{display:none}.cardhead{display:flex;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:12px}h2{font-size:14px;margin:0;overflow-wrap:anywhere}.cardhead p{color:#566782;font-size:12px;margin:4px 0}.status{font-size:11px;font-weight:700;padding:5px 8px;border-radius:5px;white-space:nowrap;background:#fff1cc;color:#825600}.cropped{background:#e1f5e8;color:#17673b}.unresolved{background:#fde5e4;color:#9c332b}.visuals{display:grid;grid-template-columns:1fr 1.25fr;gap:14px;align-items:center}.pic{min-width:0}.pagelabel{font-size:12px;font-weight:600;color:#52637b;margin-bottom:6px}.page{position:relative;line-height:0;border:1px solid #ccd5df;width:100%}.page img{width:100%;display:block;height:auto}.outline{position:absolute;border:2px solid #e72f36;background:#ed313312;box-shadow:0 0 0 1px white;pointer-events:none}.crop{width:100%;max-height:300px;object-fit:contain;display:block;background:#f0f3f7;border:1px solid #d7e1eb}.minor{font-size:11px;color:#607089;margin-top:5px}.missing{background:#f7f2ee;padding:26px;text-align:center;color:#845f43}dl{display:grid;grid-template-columns:108px 1fr;font-size:12px;gap:6px;margin-bottom:10px}dt{color:#62748c}dd{margin:0;overflow-wrap:anywhere}details{font-size:12px;color:#52637b}summary{cursor:pointer}details p{white-space:pre-wrap;overflow-wrap:anywhere}@media(max-width:650px){header{position:static}.visuals{grid-template-columns:1fr 1fr}.status{white-space:normal}}
    </style></head><body>"""
    summary = f'<header><h1>Document image crops</h1><p>Original source page with red bounding box, paired with the extracted image. Review previews are not approved for indexing.</p><div class="stats"><span>{len(records)} image IDs</span><span>{counts["cropped"]} cropped</span><span>{counts["changed_hocr"]+counts["crop_review"]} review previews</span><span>{counts["unresolved"]} unresolved</span></div><div class="controls"><input id="query" placeholder="Search image ID, document or description"><select id="status"><option value="">All statuses</option><option value="cropped">Cropped</option><option value="changed_hocr">Changed hOCR</option><option value="crop_review">Crop review</option><option value="unresolved">Unresolved</option></select><select id="doc"><option value="">All documents</option>{options}</select><span id="shown"></span></div></header>'
    tail = """<script>const Q=document.getElementById('query'),S=document.getElementById('status'),D=document.getElementById('doc'),C=[...document.querySelectorAll('article')];function filter(){let n=0;for(const c of C){c.hidden=!(c.dataset.search.includes(Q.value.toLowerCase())&&(!S.value||c.dataset.status===S.value)&&(!D.value||c.dataset.doc===D.value));if(!c.hidden)n++}document.getElementById('shown').textContent=n+' shown'}[Q,S,D].forEach(x=>x.addEventListener('input',filter));filter()</script></body></html>"""
    path = root/"gallery.html"
    path.write_text(head+summary+"<main>"+"".join(cards)+"</main>"+tail,encoding="utf-8")
    print(f"{path.resolve()} | {len(cards)} cards | {len(page_cache)} source page previews | {dict(counts)}",flush=True)

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("storage/images"))
    from .pipeline import SOURCE
    p.add_argument("--source",type=Path,default=SOURCE)
    a=p.parse_args()
    build(a.root,a.source)
