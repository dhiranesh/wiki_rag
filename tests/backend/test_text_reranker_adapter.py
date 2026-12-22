"""Pure offline tests for text contract and score alignment (no model or network)."""
import unittest
from types import SimpleNamespace

from backend.retrieval.reranker import TextCrossEncoderReranker, scores_in_input_order


class TextRerankerTests(unittest.TestCase):
    def test_restores_order(self):
        self.assertEqual(scores_in_input_order([{"index": 1, "score": .9},
                                                {"index": 0, "score": .2}], 2), [.2, .9])

    def test_rejects_incomplete_or_invalid_scores(self):
        for rows in ([{"index": 0, "score": .2}],
                     [{"index": 0, "score": .2}, {"index": 0, "score": .8}],
                     [{"index": 0, "score": float("nan")}, {"index": 1, "score": .8}]):
            with self.assertRaises(ValueError):
                scores_in_input_order(rows, 2)

    def test_text_only_adapter(self):
        class Engine:
            model_id = "mock-text-model"
            is_loaded = True
            weights_available = True
            def rank(self, query, passages):
                assert query == "question" and passages == ["irrelevant", "answer"]
                return [{"index": 1, "score": .9}, {"index": 0, "score": .1}]
        adapter = TextCrossEncoderReranker(SimpleNamespace(), engine=Engine())
        self.assertEqual(adapter.score("question", ["irrelevant", "answer"]), [.1, .9])
        with self.assertRaises(TypeError):
            adapter.score("question", [b"image bytes"])
        self.assertEqual(adapter.score("question", []), [])
