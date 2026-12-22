"""Stateful deterministic TOC reconstruction from native heading evidence."""
from __future__ import annotations
import re
import unicodedata
from collections import Counter
from bs4 import BeautifulSoup
from .layout import HEADER_LABELS, MARGIN_LABELS, label_key


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def numbering(text):
    match = re.match(r"^\s*(?:chapter|part|appendix|annexure|annex)\b\s*([\w.-]*)", text, re.I)
    if match:
        return (match.group(1).rstrip(".").upper(),), 1
    match = re.match(r"^\s*((?:\d+\.)*\d+|[A-Z](?:\.\d+)+)[.)]?\s+\S", text)
    if match:
        pieces = tuple(match.group(1).split("."))
        return pieces, len(pieces)
    return (), None


def heading_level(block):
    key = label_key(block.label)
    if key not in HEADER_LABELS or not block.text.strip():
        return None
    _, depth = numbering(block.text)
    return depth or block.heading_hint or 1


def empty_state():
    return {"entries": [], "active": [], "printed": [], "margins": [], "last_page": 0}


def printed_rows(block, page):
    soup = BeautifulSoup(block.content, "html.parser")
    rows = soup.find_all("tr")
    if not rows:
        rows = soup.find_all(["li", "p"])
    if not rows:
        rows = [soup]
    result = []
    for row in rows:
        text = row.get_text(" ", strip=True)
        match = re.match(r"^(.+?)(?:\s*\.{2,}\s*|\s+)(\d+|[ivxlcdm]+)(?:\s*[-–]\s*\d+)?$", text, re.I)
        if match and match.group(1).strip():
            result.append({"heading": match.group(1).strip(), "printed": match.group(2),
                           "source": block.id, "source_page": page})
    return result


def update(state, blocks, page):
    if page != state["last_page"] + 1:
        raise ValueError("TOC updates must be in contiguous physical order")
    entries = state["entries"]
    active = state["active"]
    substantive = False
    for block in blocks:
        key = label_key(block.label)
        if key in MARGIN_LABELS:
            value = normalized(block.text)
            if value and value not in state["margins"]:
                state["margins"].append(value)
            continue
        if key == "table-of-contents":
            state["printed"].extend(printed_rows(block, page))
            continue
        level = heading_level(block)
        if level is None:
            if key != "blank-page":
                substantive = True
            continue
        title = block.text
        if normalized(title) in {"contents", "table of contents"}:
            # A real heading for a printed TOC is retained in hOCR, not the reconstructed outline.
            continue
        number, _ = numbering(title)
        # Same currently-open heading is a continuation, not a fresh section.
        previous = next((entries[i] for i in reversed(active) if entries[i]["level"] == level), None)
        if previous and normalized(previous["heading"]) == normalized(title):
            previous["repeated_ids"].append(block.id)
            substantive = True
            continue
        boundary = page if substantive else max(1, page - 1)
        while active:
            candidate = entries[active[-1]]
            if candidate["level"] < level:
                break
            candidate["end"] = max(candidate["start"], boundary)
            active.pop()
        parent = None
        # Prefer an observed compatible parent. A missing numbered ancestor
        # must not be invented, or force an unrelated active section closed.
        for index in reversed(active):
            candidate = entries[index]
            prefix = tuple(candidate["number"])
            if not number or not prefix or number[:len(prefix)] == prefix:
                parent = candidate["id"]
                break
        entries.append({"id": block.id, "heading": title, "number": list(number),
                        "level": level, "parent": parent, "start": page, "end": None,
                        "repeated_ids": []})
        active.append(len(entries) - 1)
        substantive = True
    state["last_page"] = page
    return state


def close(state, total):
    if state["last_page"] != total:
        raise ValueError("Cannot finalize incomplete TOC")
    for idx in state["active"]:
        state["entries"][idx]["end"] = total
    state["active"].clear()


def printed_matches(state):
    by_title = {}
    for entry in state["entries"]:
        by_title.setdefault(normalized(entry["heading"]), []).append(entry)
    # Calibrate printed-to-physical offsets only from matching observed headings.
    offsets = Counter()
    for row in state["printed"]:
        candidates = by_title.get(normalized(row["heading"]), [])
        if len(candidates) == 1 and row["printed"].isdigit():
            offsets[candidates[0]["start"] - int(row["printed"])] += 1
    ranked = offsets.most_common()
    offset = ranked[0][0] if ranked and ranked[0][1] >= 2 and (
        len(ranked) == 1 or ranked[0][1] > ranked[1][1]) else None
    for row in state["printed"]:
        candidates = by_title.get(normalized(row["heading"]), [])
        if len(candidates) > 1 and offset is not None and row["printed"].isdigit():
            candidates = [e for e in candidates if e["start"] == int(row["printed"]) + offset]
        yield row, candidates[0] if len(candidates) == 1 else None


def md(text):
    text = str(text).replace("\n", " ").replace("\r", " ")
    return re.sub(r"([\\`*_{}\[\]<>|])", r"\\\1", text)


def render(state, doc_id):
    lines = ["# Document TOC", "", f"Document: `{doc_id}`", "",
             "Physical PDF pages (1-based); open sections extend through the latest processed page.", ""]
    depths = {}
    for entry in state["entries"]:
        depth = depths.get(entry["parent"], -1) + 1
        depths[entry["id"]] = depth
        end = entry["end"] if entry["end"] is not None else state["last_page"]
        pending = " (open)" if entry["end"] is None else ""
        lines.append(f'{"  " * depth}- [{md(entry["heading"])}](document.hocr#{entry["id"]}) '
                     f'— pp. {entry["start"]}–{end}{pending} (level {entry["level"]})')
    if not state["entries"]:
        lines.append("No verified headings detected yet.")
    if state["printed"]:
        lines.extend(["", "## Printed TOC evidence (not additional headings)", "",
                      "| Printed heading | Printed page | Verified physical page | Source |",
                      "| --- | --- | --- | --- |"])
        for row, match in printed_matches(state):
            verified = f'[{match["start"]}](document.hocr#{match["id"]})' if match else "Unresolved"
            lines.append(f'| {md(row["heading"])} | {md(row["printed"])} | {verified} | '
                         f'[{row["source_page"]}](document.hocr#{row["source"]}) |')
    return "\n".join(lines) + "\n"

