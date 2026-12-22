"""Offline deterministic tests: no PDF loader, model, server or network."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.ingestion.extraction.layout import parse_layout, pixel_bbox
from backend.ingestion.pipeline import DocumentStore
from backend.ingestion.extraction import toc


def native(label, content, bbox="0 0 1000 1000"):
    return f'<div data-bbox="{bbox}" data-label="{label}">{content}</div>'


def heading(text, tag="h1"):
    return native("Section-Header", f"<{tag}>{text}</{tag}>", "10 10 900 100")


def blocks(raw, page=1):
    return parse_layout(raw, page, 100, 200)


class LayoutTests(unittest.TestCase):
    def test_coordinate_conversion(self):
        self.assertEqual(pixel_bbox("100 200 850 650", 2000, 1000), (200, 200, 1700, 650))
        self.assertEqual(pixel_bbox("1 1 2 2", 100, 100), (0, 0, 1, 1))
        for bad in ("0 0 1001 1000", "200 100 100 200", "0 0 0 0", "foo"):
            with self.assertRaises(ValueError):
                pixel_bbox(bad, 100, 100)

    def test_table_and_visual_ids(self):
        raw = heading("1 Introduction") + native("Table", "<table><tr><td>A</td></tr></table>")
        parsed = blocks(raw, 3)
        self.assertEqual(parsed[1].id, "p000003_b0002")
        self.assertTrue(parsed[1].visual)
        self.assertIn("<td>A</td>", parsed[1].content)
        self.assertFalse(parsed[0].visual)

    def test_safe_markup(self):
        raw = native("Image", '<img src="https://example.com" alt="A figure"><p onclick="bad()">Text</p>')
        b = blocks(raw)[0]
        self.assertNotIn("onclick", b.content)
        self.assertNotIn("https://", b.content)
        self.assertIn("A figure", b.content)

    def test_reject_nonlayout(self):
        for raw in ("# Markdown", native("Text", "a", "1 2"), native("Text", "a") + "lost text"):
            with self.assertRaises(ValueError):
                blocks(raw)


class TocTests(unittest.TestCase):
    def test_cross_page_hierarchy_and_dedup(self):
        state = toc.empty_state()
        toc.update(state, blocks(heading("1 Chapter") + heading("1.1 Subsection", "h2")), 1)
        toc.update(state, blocks(native("Page-Header", "Running title") +
                                 heading("1.1 Subsection", "h2") + native("Text", "Continuation"), 2), 2)
        toc.update(state, blocks(heading("2 Next"), 3), 3)
        toc.close(state, 3)
        entries = state["entries"]
        self.assertEqual(len(entries), 3)
        self.assertEqual(entries[1]["parent"], entries[0]["id"])
        self.assertEqual(entries[0]["end"], 2)
        self.assertEqual(entries[1]["repeated_ids"], ["p000002_b0002"])
        self.assertEqual(entries[2]["end"], 3)

    def test_printed_toc_not_verified_until_observed(self):
        state = toc.empty_state()
        raw = native("Table-Of-Contents", "<p>1 Intro .... 1</p><p>2 Missing .... 8</p>")
        toc.update(state, blocks(raw), 1)
        self.assertFalse(state["entries"])
        toc.update(state, blocks(heading("1 Intro"), 2), 2)
        matches = list(toc.printed_matches(state))
        self.assertEqual(matches[0][1]["start"], 2)
        self.assertIsNone(matches[1][1])

    def test_excerpt_without_invented_parent(self):
        state = toc.empty_state()
        toc.update(state, blocks(heading("4.6.3.6 Existing section", "h4")), 1)
        self.assertEqual(state["entries"][0]["level"], 4)
        self.assertIsNone(state["entries"][0]["parent"])

    def test_same_page_boundary(self):
        state = toc.empty_state()
        toc.update(state, blocks(heading("1 A") + native("Text", "body") + heading("2 B")), 1)
        toc.close(state, 1)
        self.assertEqual(state["entries"][0]["end"], 1)
        self.assertEqual(state["entries"][1]["start"], 1)


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.output = Path(self.temp.name)
        self.image = Image.new("RGB", (100, 200), "blue")
        self.backend = Mock()
        self.backend.infer.return_value = {
            "raw": heading("1 Intro") + native("Figure", "<p>Figure</p>", "100 200 850 650"),
            "finish_reason": "stop", "usage": {}}

    def tearDown(self):
        self.temp.cleanup()

    def store(self):
        return DocumentStore(self.output, "document_test", "hash", 2, {"model": "chandra-test"})

    def test_separate_checkpoint_root_resume(self):
        artifacts = self.output / "artifacts"
        checkpoints = self.output / "checkpoints"
        config = {"model": "chandra-test"}
        store = DocumentStore(artifacts, "document_test", "hash", 1, config,
                              checkpoint_root=checkpoints)
        store.obtain(1, self.image, False, self.backend, "prompt")
        store.commit(1)
        store.finish()
        resumed = DocumentStore(artifacts, "document_test", "hash", 1, config,
                                checkpoint_root=checkpoints)
        resumed.recover_projections()
        resumed.validate()
        self.assertTrue((checkpoints / "document_test" / "state.json").is_file())
        self.assertTrue((artifacts / "document_test" / "document.hocr").is_file())
        self.assertFalse((artifacts / ".checkpoints").exists())
        self.assertEqual(self.backend.infer.call_count, 1)

    def test_cache_resume_and_synchronization(self):
        store = self.store()
        store.obtain(1, self.image, False, self.backend, "prompt")
        store.commit(1)
        store.obtain(2, self.image, True, self.backend, "prompt")
        recovered = self.store()
        self.assertEqual(recovered.state["processed"], 1)
        recovered.obtain(2, self.image, True, self.backend, "prompt")
        self.assertEqual(self.backend.infer.call_count, 2)
        recovered.commit(2)
        recovered.finish()
        self.assertTrue(self.store().state["complete"])
        index = (recovered.output / "visual_index.md").read_text()
        self.assertIn("| p000002_scan.png | 2 | (0, 0, 100, 200) |", index)
        self.assertIn("| p000001_b0002.png | 1 | (10, 40, 85, 130) |", index)
        with Image.open(recovered.output / "images/p000001_b0002.png") as crop:
            self.assertEqual(crop.size, (75, 90))
        recovered.validate()

    def test_failed_generation_does_not_commit(self):
        store = self.store()
        self.backend.infer.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            store.obtain(1, self.image, False, self.backend, "prompt")
        self.assertFalse(store.cached(1))
        self.assertEqual(store.state["processed"], 0)

    def test_malformed_success_retains_raw_cache(self):
        store = self.store()
        self.backend.infer.return_value["raw"] = "# missing native layout"
        store.obtain(1, self.image, False, self.backend, "prompt")
        with self.assertRaises(ValueError):
            store.commit(1)
        self.assertTrue(store.cached(1))
        self.assertEqual(store.state["processed"], 0)

    def test_out_of_order_commit_rejected(self):
        with self.assertRaises(ValueError):
            self.store().commit(2)

    def test_corrupt_cache_rejected(self):
        store = self.store()
        store.obtain(1, self.image, False, self.backend, "prompt")
        store.paths(1)[0].write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            store.cached(1)

    def test_missing_crop_recovered_without_generation(self):
        store = self.store()
        store.obtain(1, self.image, False, self.backend, "prompt")
        store.commit(1)
        crop = store.output / "images/p000001_b0002.png"
        crop.unlink()
        recovered = self.store()
        recovered.recover_projections()
        self.assertTrue(crop.is_file())
        self.assertEqual(self.backend.infer.call_count, 1)


if __name__ == "__main__":
    unittest.main()

