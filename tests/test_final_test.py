import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluate_test_retrieval import aggregate, load_test


class FinalTestChecks(unittest.TestCase):
    def test_test_input_must_match_original_including_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, raw = root / "processed", root / "raw"
            data.mkdir()
            (raw / "data").mkdir(parents=True)
            questions = [
                {"question_id": f"q{i}", "question": f"question {i}"}
                for i in range(138)
            ]
            labels = [
                {
                    "question_id": f"q{i}",
                    "original_split": "test",
                    "gold_answer": "a",
                    "gold_evidence": [{"doc_id": "d", "pages": [1]}],
                }
                for i in range(138)
            ]
            original = [
                {
                    **q,
                    **{k: v for k, v in label.items() if k != "original_split"},
                    "split": "test",
                }
                for q, label in zip(questions, labels, strict=True)
            ]

            def save(path, rows):
                path.write_text(
                    "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
                )

            save(data / "test_queries.jsonl", questions)
            save(data / "test_labels.jsonl", labels)
            save(raw / "data/dataset.jsonl", original)
            with (
                patch("evaluate_test_retrieval.DATA", data),
                patch("evaluate_test_retrieval.RAW", raw),
            ):
                self.assertEqual(len(load_test()[0]), 138)
                labels[0]["gold_answer"] = "changed"
                save(data / "test_labels.jsonl", labels)
                with self.assertRaisesRegex(ValueError, "differs"):
                    load_test()

    def test_aggregate_only_expected_metric_prefix(self):
        rows = [
            {"doc_recall@5": 1.0, "page_recall@5": 0.5},
            {"doc_recall@5": 0.0, "page_recall@5": 1.0},
        ]
        self.assertEqual(aggregate(rows, "doc_"), {"doc_recall@5": 0.5})


if __name__ == "__main__":
    unittest.main()
