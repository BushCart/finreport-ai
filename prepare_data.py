"""Validate Financial QA and prepare reproducible document-disjoint splits."""

import argparse
import hashlib
import json
import random
import subprocess
from collections import Counter
from itertools import combinations
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent
DATASET_COMMIT = "bcfe01f95492357e2f43cfe7b5d431d7a533de42"
SEED = 42
VALIDATION_FRACTION = 0.2


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_output(repo, *args):
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True, encoding="utf-8"
    ).strip()


def build_registry(repo):
    data = repo / "data"
    registry = {}
    for path in sorted((data / "raw").rglob("*.pdf")):
        parts = path.relative_to(data / "raw").parts
        if len(parts) != 3 or not parts[1].isdigit():
            raise ValueError(f"Unexpected PDF path: {path}")
        bank, year, filename = parts
        report_type = Path(filename).stem
        doc_id = f"{bank}_{year}_{report_type}"
        if doc_id in registry:
            raise ValueError(f"Duplicate document ID: {doc_id}")
        with pymupdf.open(path) as pdf:
            pages = pdf.page_count
        if pages < 1:
            raise ValueError(f"Empty PDF: {path}")
        record = {
            "doc_id": doc_id,
            "bank": bank,
            "year": int(year),
            "report_type": report_type,
            "pdf_path": path.relative_to(repo).as_posix(),
            "page_count": pages,
            "pdf_sha256": sha256(path),
        }
        for kind in ("parsed", "preprocessed"):
            md = data / kind / bank / year / f"{report_type}_parsed.md"
            record[f"{kind}_path"] = (
                md.relative_to(repo).as_posix() if md.is_file() else None
            )
            record[f"{kind}_sha256"] = sha256(md) if md.is_file() else None
        registry[doc_id] = record
    if not registry:
        raise ValueError("No PDF documents found")
    return registry


def load_questions(path, registry):
    rows = []
    ids, questions = set(), set()
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("record must be an object")
            for key in ("question_id", "question", "gold_answer"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"invalid {key}")
            if row["question_id"] in ids or row["question"].strip() in questions:
                raise ValueError("duplicate question ID or text")
            if row.get("split") not in ("train", "test"):
                raise ValueError("invalid split")
            evidence = row.get("gold_evidence")
            if not isinstance(evidence, list) or not evidence:
                raise ValueError("empty or invalid evidence")
            seen = set()
            for item in evidence:
                if not isinstance(item, dict) or item.get("doc_id") not in registry:
                    raise ValueError("unknown evidence document")
                doc_id = item["doc_id"]
                pages = item.get("pages")
                if not isinstance(pages, list) or not pages:
                    raise ValueError("empty or invalid evidence pages")
                for page in pages:
                    if (
                        type(page) is not int
                        or not 1 <= page <= registry[doc_id]["page_count"]
                    ):
                        raise ValueError(f"invalid page {page} in {doc_id}")
                    if (doc_id, page) in seen:
                        raise ValueError("duplicate evidence page")
                    seen.add((doc_id, page))
            ids.add(row["question_id"])
            questions.add(row["question"].strip())
            rows.append(row)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not rows or {row["split"] for row in rows} != {"train", "test"}:
        raise ValueError("Both original train and test must be nonempty")
    return rows


def document_ids(row):
    return {item["doc_id"] for item in row["gold_evidence"]}


def split_train(rows, seed=SEED, fraction=VALIDATION_FRACTION):
    """Find the closest attainable size by subset sum over document components."""
    if not 0 < fraction < 1 or not rows:
        raise ValueError("A nonempty train and fraction between 0 and 1 are required")
    parent = {doc: doc for row in rows for doc in document_ids(row)}

    def find(doc):
        while parent[doc] != doc:
            parent[doc] = parent[parent[doc]]
            doc = parent[doc]
        return doc

    for row in rows:
        docs = sorted(document_ids(row))
        for doc in docs[1:]:
            parent[find(doc)] = find(docs[0])
    groups = {}
    for row in rows:
        key = find(sorted(document_ids(row))[0])
        groups.setdefault(key, []).append(row)
    components = sorted(groups.values(), key=lambda g: min(r["question_id"] for r in g))
    if len(components) < 2:
        raise ValueError(
            "Cannot make document-disjoint train/validation: fewer than two components"
        )
    random.Random(seed).shuffle(components)
    attainable = {0: ()}
    for index, group in enumerate(components):
        for size, chosen in list(attainable.items()):
            attainable.setdefault(size + len(group), (*chosen, index))
    target = len(rows) * fraction
    best = min(
        (n for n in attainable if 0 < n < len(rows)), key=lambda n: (abs(n - target), n)
    )
    chosen = set(attainable[best])
    validation_ids = {row["question_id"] for i in chosen for row in components[i]}
    return (
        [row for row in rows if row["question_id"] not in validation_ids],
        [row for row in rows if row["question_id"] in validation_ids],
        sorted((len(group) for group in components), reverse=True),
    )


def check_disjoint(splits):
    docs = {
        name: set().union(*(document_ids(row) for row in rows))
        for name, rows in splits.items()
    }
    overlaps = {}
    for left, right in combinations(splits, 2):
        overlap = sorted(docs[left] & docs[right])
        overlaps[f"{left}__{right}"] = overlap
        if overlap:
            raise ValueError(
                f"Evidence document overlap between {left} and {right}: {overlap}"
            )
    return overlaps


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(repo, output):
    repo, output = repo.resolve(), output.resolve()
    if repo == output or repo in output.parents:
        raise ValueError("Output must be outside the raw dataset repository")
    commit = git_output(repo, "rev-parse", "HEAD")
    if commit != DATASET_COMMIT:
        raise ValueError(f"Expected dataset commit {DATASET_COMMIT}, found {commit}")
    if git_output(repo, "status", "--porcelain", "--untracked-files=all", "--", "data"):
        raise ValueError("Dataset data directory has modified or untracked files")
    registry = build_registry(repo)
    source = repo / "data" / "dataset.jsonl"
    rows = load_questions(source, registry)
    train, validation, component_sizes = split_train(
        [r for r in rows if r["split"] == "train"]
    )
    splits = {
        "train": train,
        "validation": validation,
        "test": [r for r in rows if r["split"] == "test"],
    }
    overlaps = check_disjoint(splits)
    stats = {}
    for name, subset in splits.items():
        docs = set().union(*(document_ids(row) for row in subset))
        pages = {
            (e["doc_id"], page)
            for row in subset
            for e in row["gold_evidence"]
            for page in e["pages"]
        }
        stats[name] = {
            "questions": len(subset),
            "evidence_documents": len(docs),
            "unique_evidence_pages": len(pages),
            "multi_document_questions": sum(
                len(document_ids(row)) > 1 for row in subset
            ),
            "evidence_documents_by_bank": dict(
                sorted(Counter(registry[d]["bank"] for d in docs).items())
            ),
            "evidence_documents_by_year": dict(
                sorted(Counter(str(registry[d]["year"]) for d in docs).items())
            ),
        }
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "documents.jsonl", registry.values())
    for name, subset in splits.items():
        write_jsonl(
            output / f"{name}_queries.jsonl",
            (
                {"question_id": r["question_id"], "question": r["question"]}
                for r in subset
            ),
        )
        write_jsonl(
            output / f"{name}_labels.jsonl",
            (
                {
                    "question_id": r["question_id"],
                    "gold_answer": r["gold_answer"],
                    "gold_evidence": r["gold_evidence"],
                    "original_split": r["split"],
                }
                for r in subset
            ),
        )
    manifest = {
        "dataset_commit": commit,
        "dataset_jsonl_sha256": sha256(source),
        "seed": SEED,
        "validation_target_fraction": VALIDATION_FRACTION,
        "validation_actual_fraction": len(validation) / (len(train) + len(validation)),
        "component_question_counts": component_sizes,
        "documents": len(registry),
        "splits": stats,
        "evidence_document_overlaps": overlaps,
        "missing_parsed_documents": [
            d for d, r in registry.items() if r["parsed_path"] is None
        ],
        "missing_preprocessed_documents": [
            d for d, r in registry.items() if r["preprocessed_path"] is None
        ],
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/raw/financial_qa")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args()
    print(json.dumps(prepare(args.dataset, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
