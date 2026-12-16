"""Evaluate frozen retrieval configurations on the original test split."""

import csv
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from bm25_baseline import RAW, build_index, score, search, tokenize
from freeze_test import freeze
from page_retrieval import (
    CACHE,
    DATA,
    MODELS,
    REVISIONS,
    ROOT,
    WEIGHTS,
    bm25_tokens,
    encode,
    metrics,
    prepare_text,
    read_jsonl,
)
from prepare_data import sha256
from rag_experiment import load_corpus

OUTPUT = ROOT / "reports/test/retrieval"


def load_test():
    queries = read_jsonl(DATA / "test_queries.jsonl")
    labels = read_jsonl(DATA / "test_labels.jsonl")
    original = [
        row for row in read_jsonl(RAW / "data/dataset.jsonl") if row["split"] == "test"
    ]
    if len(queries) != 138 or len(labels) != 138:
        raise ValueError("Expected the original 138 test questions")
    if any(set(q) != {"question_id", "question"} for q in queries):
        raise ValueError("Unexpected query fields")
    restored = [
        {
            **q,
            **{k: v for k, v in label.items() if k != "original_split"},
            "split": label["original_split"],
        }
        for q, label in zip(queries, labels, strict=True)
    ]
    if restored != original:
        raise ValueError("Prepared test differs from original dataset")
    return queries, {row["question_id"]: row for row in labels}


def markdown_corpus():
    provenance = json.loads(
        (ROOT / "reports/bm25/summary.json").read_text(encoding="utf-8")
    )
    if provenance["documents_sha256"] != sha256(DATA / "documents.jsonl"):
        raise ValueError("Document registry differs from validation")
    if provenance["processed_manifest_sha256"] != sha256(DATA / "manifest.json"):
        raise ValueError("Prepared-data manifest differs from validation")
    docs = read_jsonl(DATA / "documents.jsonl")
    if len(docs) != 55:
        raise ValueError("Expected 55 Markdown documents")
    corpus = []
    for doc in docs:
        path = (RAW / doc["parsed_path"]).resolve()
        if RAW.resolve() not in path.parents or sha256(path) != doc["parsed_sha256"]:
            raise ValueError(f"Markdown checksum mismatch: {path}")
        corpus.append((doc["doc_id"], path.read_text(encoding="utf-8")))
    return corpus


def aggregate(records, prefix):
    fields = [key for key in records[0] if key.startswith(prefix)]
    return {key: statistics.mean(row[key] for row in records) for key in fields}


def run_markdown(queries, labels):
    index, chunks, _, _ = build_index(markdown_corpus(), 512, 1.5, 0.25)
    rows = []
    for query in queries:
        started = time.perf_counter()
        ranked = search(index, chunks, query["question"])
        elapsed = (time.perf_counter() - started) * 1000
        gold = {
            item["doc_id"] for item in labels[query["question_id"]]["gold_evidence"]
        }
        docs = [item["doc_id"] for item in ranked]
        row = {
            "question_id": query["question_id"],
            "retrieved_top20": docs[:20],
            "gold_documents": sorted(gold),
            "latency_ms": elapsed,
        }
        row.update({f"doc_{key}": value for key, value in score(docs, gold).items()})
        rows.append(row)
    return rows


def run_page(model, chunks, queries, labels, rank):
    rows = []
    for query in queries:
        started = time.perf_counter()
        ordering = rank(query["question"])
        elapsed = (time.perf_counter() - started) * 1000
        evidence = labels[query["question_id"]]["gold_evidence"]
        gold_docs = {e["doc_id"] for e in evidence}
        gold_pages = {(e["doc_id"], page) for e in evidence for page in e["pages"]}
        ranked_docs = [chunks[i]["doc_id"] for i in ordering]
        ranked_pages = [
            (chunks[i]["doc_id"], chunks[i]["page_number"]) for i in ordering
        ]
        row = {
            "question_id": query["question_id"],
            "model": model,
            "gold_pages": sorted(gold_pages),
            "retrieved_top20": [
                {
                    "doc_id": chunks[i]["doc_id"],
                    "page_number": chunks[i]["page_number"],
                    "chunk_id": chunks[i]["chunk_id"],
                }
                for i in ordering[:20]
            ],
            "latency_ms": elapsed,
        }
        row.update(
            {
                f"doc_{key}": value
                for key, value in metrics(ranked_docs, gold_docs).items()
            }
        )
        row.update(
            {
                f"page_{key}": value
                for key, value in metrics(ranked_pages, gold_pages).items()
            }
        )
        rows.append(row)
    return rows


def save(name, rows):
    with (OUTPUT / f"{name}_per_question.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    times = [r["latency_ms"] for r in rows]
    return {
        "model": name,
        "questions": len(rows),
        **aggregate(rows, "doc_"),
        **aggregate(rows, "page_"),
        "search_p50_ms": float(np.percentile(times, 50)),
        "search_p95_ms": float(np.percentile(times, 95)),
    }


def main():
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    frozen = freeze()
    queries, labels = load_test()
    chunks, digest = load_corpus()
    if digest != frozen["page_corpus_sha256"]:
        raise ValueError("Page corpus differs from frozen validation corpus")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summaries = [save("markdown_bm25", run_markdown(queries, labels))]
    index = BM25Okapi([bm25_tokens(c["text"]) for c in chunks], k1=2.0, b=0.25)
    summaries.append(
        save(
            "page_bm25",
            run_page(
                "page_bm25",
                chunks,
                queries,
                labels,
                lambda q: np.argsort(-index.get_scores(tokenize(q)), kind="stable"),
            ),
        )
    )
    cache_hashes = {}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for key in ("e5", "bge_m3"):
        local_dir = os.environ.get("FINREPORT_MODEL_DIR")
        path = str(ROOT / local_dir / key) if local_dir else MODELS[key]
        if local_dir:
            filename, expected = WEIGHTS[key]
            if sha256(Path(path) / filename) != expected:
                raise ValueError(f"Weight checksum mismatch: {key}")
        tokeniser = AutoTokenizer.from_pretrained(
            path, revision=REVISIONS[key], use_fast=True
        )
        model = (
            AutoModel.from_pretrained(path, revision=REVISIONS[key]).to(device).eval()
        )
        cache_key = hashlib.sha256(
            f"{digest}|{MODELS[key]}|{REVISIONS[key]}|{torch.__version__}|{transformers.__version__}|v1".encode()
        ).hexdigest()
        cache_path = CACHE / f"{cache_key}.npy"
        if not cache_path.is_file():
            raise FileNotFoundError(
                f"Required existing embedding cache missing: {cache_path}"
            )
        vectors = np.load(cache_path, allow_pickle=False)
        if vectors.shape[0] != len(chunks) or not np.isfinite(vectors).all():
            raise ValueError("Invalid embedding cache")
        cache_hashes[key] = sha256(cache_path)

        def rank(question, key=key, tokeniser=tokeniser, model=model, vectors=vectors):
            vector = encode(
                [prepare_text(question, key, query=True)], tokeniser, model, key, device
            )[0]
            return np.argsort(-(vectors @ vector), kind="stable")

        rank("warmup")
        summaries.append(save(key, run_page(key, chunks, queries, labels, rank)))
        del rank, model
        if device == "cuda":
            torch.cuda.empty_cache()
    keys = list(dict.fromkeys(key for result in summaries for key in result))
    with (OUTPUT / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(summaries)
    pages_present = {(row["doc_id"], row["page_number"]) for row in chunks}
    missing = sorted(
        {
            (e["doc_id"], p)
            for label in labels.values()
            for e in label["gold_evidence"]
            for p in e["pages"]
        }
        - pages_present
    )
    summary = {
        "split": "original_test",
        "questions": len(queries),
        "frozen_config_sha256": sha256(ROOT / "reports/test/frozen_config.json"),
        "queries_sha256": sha256(DATA / "test_queries.jsonl"),
        "labels_sha256": sha256(DATA / "test_labels.jsonl"),
        "embedding_cache_sha256": cache_hashes,
        "missing_gold_pages_in_corpus": missing,
        "device": device,
        "results": summaries,
    }
    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
