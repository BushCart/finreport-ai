import json
import tempfile
import unittest
from pathlib import Path

from prepare_data import ROOT, check_disjoint, load_questions, prepare, split_train


def row(identifier, docs):
    return {
        "question_id": identifier,
        "question": f"Question {identifier}",
        "gold_answer": "answer",
        "gold_evidence": [{"doc_id": doc, "pages": [1]} for doc in docs],
        "split": "train",
    }


class PreparationTests(unittest.TestCase):
    @unittest.skipUnless(
        (ROOT / "data/raw/financial_qa/.git").exists(), "dataset not available"
    )
    def test_real_dataset_outputs_are_reproducible_and_test_is_preserved(self):
        repo = ROOT / "data/raw/financial_qa"
        source = [
            json.loads(line)
            for line in (repo / "data/dataset.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "first", Path(tmp) / "second"
            prepare(repo, first)
            prepare(repo, second)
            self.assertEqual(
                {p.name: p.read_bytes() for p in first.iterdir()},
                {p.name: p.read_bytes() for p in second.iterdir()},
            )
            for name in ("train", "validation", "test"):
                queries = [
                    json.loads(line)
                    for line in (first / f"{name}_queries.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines()
                ]
                self.assertTrue(
                    all(set(q) == {"question_id", "question"} for q in queries)
                )
            queries = [
                json.loads(line)
                for line in (first / "test_queries.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            labels = [
                json.loads(line)
                for line in (first / "test_labels.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            reconstructed = [
                {
                    **q,
                    **{k: v for k, v in label.items() if k != "original_split"},
                    "split": label["original_split"],
                }
                for q, label in zip(queries, labels, strict=True)
            ]
            self.assertEqual(reconstructed, [r for r in source if r["split"] == "test"])

    def test_components_are_transitive_and_closest_size_is_selected(self):
        rows = [row("a", ["a", "b"]), row("b", ["b", "c"])]
        rows += [row(str(i), [f"d{i}"]) for i in range(8)]
        train, validation, sizes = split_train(rows, seed=42, fraction=0.2)
        self.assertEqual(len(validation), 2)
        self.assertEqual(sizes[0], 2)
        self.assertEqual(
            check_disjoint({"train": train, "validation": validation}),
            {"train__validation": []},
        )
        self.assertEqual(
            (train, validation, sizes), split_train(rows, seed=42, fraction=0.2)
        )

    def test_single_component_fails(self):
        with self.assertRaisesRegex(ValueError, "fewer than two components"):
            split_train([row("a", ["a", "b"]), row("b", ["b"])])

    def test_overlap_fails(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            check_disjoint({"train": [row("a", ["doc"])], "test": [row("b", ["doc"])]})

    def test_load_validates_evidence_and_duplicates(self):
        registry = {"doc": {"page_count": 2}}
        good = row("a", ["doc"])
        other = row("b", ["doc"])
        other["split"] = "test"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.jsonl"

            def save(rows):
                path.write_text(
                    "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
                )

            save([good, other])
            self.assertEqual(load_questions(path, registry), [good, other])
            for pages in ([0], [3], [True], [], [1, 1]):
                bad = row("a", ["doc"])
                bad["gold_evidence"][0]["pages"] = pages
                save([bad, other])
                with self.subTest(pages=pages), self.assertRaises(ValueError):
                    load_questions(path, registry)
            save([good, good, other])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_questions(path, registry)


if __name__ == "__main__":
    unittest.main()
