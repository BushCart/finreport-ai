import math
import unittest

from bm25_baseline import build_index, chunks, clean, score, search, tokenize


class BM25Tests(unittest.TestCase):
    def test_clean_preserves_table_and_financial_symbols(self):
        text = (
            "<table><tr><th>Год</th><th>Сумма ₽</th></tr>"
            "<tr><td>2024</td><td>−1,25%</td></tr></table>"
        )
        cleaned = clean(text)
        self.assertIn("Год | Сумма ₽", cleaned)
        self.assertIn("2024 | −1,25%", cleaned)
        self.assertEqual(
            tokenize("−1,25% +200 ₽ USD"), ["−", "1,25%", "+200", "₽", "usd"]
        )

    def test_chunking_keeps_rows_whole_and_handles_long_rows(self):
        text = "<table><tr><td>one two</td></tr><tr><td>three four</td></tr></table>"
        self.assertEqual(chunks(text, 2), ["| one two", "| three four"])
        self.assertEqual(chunks("one two three", 2), ["one two three"])

    def test_metrics_deduplicate_documents_at_chunk_ranks(self):
        metrics = score(["a", "a", "x", "b", "b"], {"a", "b"})
        self.assertEqual(metrics["recall@5"], 1)
        self.assertEqual(metrics["all_evidence@5"], 1)
        self.assertEqual(metrics["mrr"], 1)
        expected = (1 + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
        self.assertAlmostEqual(metrics["ndcg@5"], expected)
        self.assertEqual(score(["x"] * 20, {"a"})["mrr"], 0)
        self.assertEqual(score(["a"] * 5 + ["b"], {"a", "b"})["recall@5"], 0.5)

    def test_index_and_search_use_document_text(self):
        corpus = [("a", "отчет золото"), ("b", "отчет кредит"), ("c", "отчет депозит")]
        index, records, _, _ = build_index(corpus, 10, 1.5, 0.75)
        result = search(index, records, "кредит")[0]
        self.assertEqual(result["doc_id"], "b")
        self.assertEqual(result["text"], "отчет кредит")
        self.assertIn("score", result)
        self.assertTrue(all("page" not in row for row in records))


if __name__ == "__main__":
    unittest.main()
