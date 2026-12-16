import math
import unittest

import numpy as np
from rank_bm25 import BM25Okapi

from page_retrieval import bm25_tokens, common_chunks, metrics, prepare_text


class WordTokenizer:
    def __call__(self, text, **kwargs):
        return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}


class RetrievalTests(unittest.TestCase):
    def test_bm25_zero_token_chunk_produces_finite_scores(self):
        index = BM25Okapi([bm25_tokens("***"), bm25_tokens("важный текст")], b=1.0)
        self.assertTrue(np.isfinite(index.get_scores(["важный"])).all())

    def test_long_chunks_split_without_losing_text_or_page_metadata(self):
        chunks = [
            {"doc_id": "d", "page_number": 7, "chunk_id": "c", "text": "a" * 1000}
        ]
        parts = common_chunks(chunks, WordTokenizer())
        self.assertEqual("".join(p["text"] for p in parts), chunks[0]["text"])
        self.assertEqual([len(p["text"]) for p in parts], [480, 480, 40])
        self.assertTrue(
            all(p["doc_id"] == "d" and p["page_number"] == 7 for p in parts)
        )
        self.assertEqual(len({p["chunk_id"] for p in parts}), 3)

    def test_metrics_deduplicate_at_chunk_ranks(self):
        result = metrics([("a", 1), ("a", 1), ("x", 1), ("a", 2)], {("a", 1), ("a", 2)})
        self.assertEqual(result["recall@5"], 1)
        self.assertEqual(result["mrr"], 1)
        self.assertAlmostEqual(
            result["ndcg@5"], (1 + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
        )
        self.assertEqual(metrics(["x"] * 20, {"a"})["all_evidence@20"], 0)

    def test_model_prefixes(self):
        self.assertEqual(prepare_text("текст", "e5"), "passage: текст")
        self.assertEqual(prepare_text("вопрос", "e5", query=True), "query: вопрос")
        self.assertEqual(prepare_text("вопрос", "bge_m3", query=True), "вопрос")


if __name__ == "__main__":
    unittest.main()
