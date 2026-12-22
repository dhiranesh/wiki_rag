"""Parse native Chandra layout HTML without a second inference."""
from __future__ import annotations

import html
import math
import re
from dataclasses import dataclass, asdict
from bs4 import BeautifulSoup, Tag

VISUAL_LABELS = {"table", "image", "figure", "diagram", "chart", "map"}
HEADER_LABELS = {"section-header", "heading", "chapter-header", "title"}
MARGIN_LABELS = {"page-header", "page-footer"}
ALLOWED_TAGS = set("div span p h1 h2 h3 h4 h5 h6 b strong i em u s sup sub br hr ul ol li table thead tbody tfoot tr td th caption colgroup col pre code blockquote math mrow mi mn mo ms mtext mfrac msqrt mroot msup msub msubsup munder mover munderover mtable mtr mtd chem input label a img".split())
SAFE_ATTRIBUTES = {"rowspan", "colspan", "scope", "start", "value", "type", "checked", "alt", "display"}


def escape(value):
    return html.escape(str(value), quote=True)


def pixel_bbox(raw: str, width: int, height: int, scale: int = 1000) -> tuple[int, int, int, int]:
    """Native layout protocol uses 0..1000; never guess coordinate units."""
    pattern = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
    raw = raw.strip().strip("[]()")
    parts = re.split(r"[\s,]+", raw)
    if len(parts) != 4 or not all(re.fullmatch(pattern, p) for p in parts):
        raise ValueError(f"Invalid Chandra bbox: {raw!r}")
    x1, y1, x2, y2 = map(float, parts)
    if not all(math.isfinite(v) and 0 <= v <= scale for v in (x1,y1,x2,y2)):
        raise ValueError(f"Out-of-range Chandra bbox: {raw!r}")
    if x1 >= x2 or y1 >= y2:
        raise ValueError(f"Empty/inverted Chandra bbox: {raw!r}")
    # Outward rounding retains the complete region; use this one tuple everywhere.
    box = (math.floor(x1 * width / scale), math.floor(y1 * height / scale),
           math.ceil(x2 * width / scale), math.ceil(y2 * height / scale))
    validate_bbox(box, width, height)
    return box


def validate_bbox(box, width, height):
    if len(box) != 4 or not all(type(v) is int for v in box):
        raise ValueError(f"Invalid pixel bbox: {box}")
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Pixel bbox outside page: {box}, {width}x{height}")


def label_key(value: str) -> str:
    return re.sub(r"[\s_]+", "-", value.strip().lower())


def safe_content(block: Tag) -> str:
    # Raw output is separately cached. Render only inert, allowlisted markup.
    soup = BeautifulSoup(block.decode_contents(), "html.parser")
    for tag in list(soup.find_all(["script", "style", "iframe", "object", "embed", "svg", "template"])):
        tag.decompose()
    for tag in list(soup.find_all(True)):
        if tag.name not in ALLOWED_TAGS:
            tag.unwrap()
            continue
        if tag.name == "img":
            # Model's alt text survives; only real crops receive src later.
            tag.replace_with(soup.new_string(tag.get("alt", "")))
            continue
        tag.attrs = {k: v for k, v in tag.attrs.items() if k in SAFE_ATTRIBUTES}
        if tag.name == "input":
            tag.attrs["disabled"] = ""
    return str(soup)


@dataclass
class Block:
    id: str
    label: str
    bbox: tuple[int, int, int, int]
    native_bbox: str
    content: str
    text: str
    heading_hint: int | None
    visual: bool

    def record(self):
        return asdict(self)


def parse_layout(raw: str, page: int, width: int, height: int) -> list[Block]:
    # Accept harmless wrappers/fences, not arbitrary Markdown output.
    clean = re.sub(r"^\s*```(?:html)?\s*|\s*```\s*$", "", raw.strip(), flags=re.I)
    soup = BeautifulSoup(clean, "html.parser")
    nodes = [n for n in soup.find_all(attrs={"data-bbox": True})
             if not n.find_parent(attrs={"data-bbox": True})]
    if not nodes:
        raise ValueError("Chandra did not return native bbox layout HTML")
    if any(n.name != "div" or not n.get("data-label") for n in nodes):
        raise ValueError("Layout block missing native div/data-label")
    # Refuse silently dropping unboxed substantive text.
    for n in nodes:
        if n.find_parent(["script", "style"]):
            raise ValueError("Invalid layout container")
    outside = BeautifulSoup(clean, "html.parser")
    for n in outside.find_all(attrs={"data-bbox": True}):
        if n.parent is not None and not n.find_parent(attrs={"data-bbox": True}):
            n.decompose()
    if outside.get_text(strip=True):
        raise ValueError("OCR output contains text outside native layout blocks")
    blocks = []
    for order, node in enumerate(nodes, 1):
        label = str(node["data-label"])
        native = str(node["data-bbox"])
        box = pixel_bbox(native, width, height)
        content = safe_content(node)
        parsed = BeautifulSoup(content, "html.parser")
        heading = parsed.find(re.compile(r"^h[1-6]$"))
        key = label_key(label)
        blocks.append(Block(
            id=f"p{page:06d}_b{order:04d}", label=label, bbox=box,
            native_bbox=native, content=content,
            text=parsed.get_text(" ", strip=True),
            heading_hint=int(heading.name[1]) if heading else None,
            visual=key in VISUAL_LABELS))
    return blocks

