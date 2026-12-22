"""Offline tests for image inventory, coordinate conversion and rank fusion."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from backend.ingestion.images.inventory import inventory, resolve, pixel_bbox, sha
from backend.ingestion.images.store import vector_literal
from backend.retrieval.modality_fusion import fuse

class ImagePipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.ocr = self.root / "ocr"
        self.raw = b'<div data-label="Figure" data-bbox="100 200 300 400"></div>'
        for folder in ("hocr","images"):
            (self.ocr/folder/"demo").mkdir(parents=True)
        (self.ocr/"hocr/demo/page_0002.hocr.html").write_bytes(self.raw)
        (self.ocr/"images/demo/page_0002.png").write_bytes(b"fixture")
        (self.source/"hocr_chunk_manifest.json").write_text(json.dumps({"demo":{"doc_id":"DOC-1",
            "source":"HOCR\\demo (1 pages)","source_files":[{"name":"page_0002.hocr.html","sha256":sha(self.raw)[:16]}]}}))
        self.rows = [dict(doc_id="DOC-1",chunk_id=i,page_number=pages,**{
            "Image id":["IMG-1"],"Bounding box coordinates for images":[[100,200,300,400]],
            "Images Description":["Example"]}) for i,pages in [(1,[1,2]),(2,[2,3])]]
        self.write_rows()

    def write_rows(self):
        (self.source/"demo_hierarchical.jsonl").write_text("\n".join(map(json.dumps,self.rows)))

    def test_dedup_and_exact_resolution(self):
        result = list(resolve(self.source,self.ocr))
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]["status"],"resolved")
        self.assertEqual(result[0]["page"],2)
        self.assertEqual(result[0]["links"],["1","2"])

    def test_changed_source_quarantined(self):
        (self.ocr/"hocr/demo/page_0002.hocr.html").write_bytes(self.raw+b" ")
        self.assertEqual(list(resolve(self.source,self.ocr))[0]["status"],"changed_hocr")

    def test_unresolved_when_bbox_missing(self):
        (self.ocr/"hocr/demo/page_0002.hocr.html").write_text("<div/>")
        self.assertEqual(list(resolve(self.source,self.ocr))[0]["status"],"unresolved")

    def test_conflicting_bbox(self):
        self.rows[1]["Bounding box coordinates for images"]=[[10,20,30,40]]
        self.write_rows()
        with self.assertRaises(ValueError): inventory(self.source)

    def test_pixel_rounding(self):
        self.assertEqual(pixel_bbox([405,116,586,254],1195,1688),(483,195,701,429))

    def test_vector_profile_contract(self):
        self.assertTrue(vector_literal([1.0]+[0.0]*2047).startswith("[1,0"))
        for value in ([0.0]*2048,[float("nan")]*2048,[1.0]):
            with self.assertRaises(ValueError): vector_literal(value)

    def test_rank_fusion_preserves_image_id(self):
        class Candidate(SimpleNamespace):
            def model_copy(self,update):
                return Candidate(**{**vars(self),**update})
        def make(chunk,query,images=None):
            return Candidate(doc_id="DOC",id=chunk+query,metadata={"chunk_id":chunk,"image_ids":images or []},
                             matched_query_ids=[query],merge_score=999 if query=="text" else -999)
        rows=fuse([make("1","text"),make("2","text")],[make("2","image",["IMG-1"])],2)
        self.assertEqual(rows[0].metadata["chunk_id"],"2")
        self.assertEqual(rows[0].metadata["image_ids"],["IMG-1"])
        self.assertEqual(rows[0].matched_query_ids,["image","text"])

if __name__ == "__main__":
    unittest.main()
