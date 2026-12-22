"""Rank-only merge of text and image evidence; no mixed cosine/CE scores."""
def fuse(text, image, limit):
    entries = {}
    for name, items in (("text",text),("image",image)):
        seen = set()
        for rank,item in enumerate(items,1):
            key = (item.doc_id,item.metadata.get("chunk_id",item.id))
            if key in seen: continue
            seen.add(key)
            e = entries.setdefault(key,{"item":item,"score":0.0,"queries":set(),"images":set()})
            e["score"] += 1/(60+rank)
            e["queries"].update(item.matched_query_ids)
            e["images"].update(item.metadata.get("image_ids",[]))
    out = []
    for e in sorted(entries.values(),key=lambda e:e["score"],reverse=True)[:limit]:
        item = e["item"]
        meta = dict(item.metadata)
        if e["images"]: meta["image_ids"] = sorted(e["images"])
        out.append(item.model_copy(update={"metadata":meta,"merge_score":e["score"],
            "matched_query_ids":sorted(e["queries"]),"hit_count":len(e["queries"])}))
    return out
