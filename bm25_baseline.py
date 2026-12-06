"""Tune a document-level BM25 baseline on validation queries only."""

import csv
import html
import json
import math
import platform
import re
import statistics
import time
from html.parser import HTMLParser

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402

from prepare_data import DATASET_COMMIT, ROOT, sha256  # noqa: E402

DATA = ROOT / "data/processed"
RAW = ROOT / "data/raw/financial_qa"
REPORT = ROOT / "reports/bm25"
SIZES = (128, 256, 512)
K1_VALUES = (0.9, 1.5, 2.0)
B_VALUES = (0.25, 0.75, 1.0)
TOKEN = re.compile(r"[+-]?\d+(?:[.,]\d+)*%?|[^\W\d_]+|[$€£¥₽%+−–—-]", re.UNICODE)


class MarkdownHTML(HTMLParser):
    """Keep table cells and rows visible; discard only HTML markup."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in ("table", "tr", "p", "br"):
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" | ")

    def handle_endtag(self, tag):
        if tag in ("table", "tr", "p"):
            self.parts.append("\n")

    def handle_data(self, data):
        self.parts.append(data)


def clean(text):
    parser = MarkdownHTML()
    parser.feed(text)
    parser.close()
    return "\n".join(
        re.sub(r"[\t \u00a0]+", " ", line).strip()
        for line in html.unescape("".join(parser.parts)).splitlines()
        if line.strip()
    )


def tokenize(text):
    return TOKEN.findall(text.casefold())


def chunks(text, size):
    """Pack whole lines/rows up to target token size; keep long rows intact."""
    result, current, count = [], [], 0
    for line in clean(text).splitlines():
        length = len(tokenize(line))
        if not length:
            continue
        if current and count + length > size:
            result.append("\n".join(current))
            current, count = [], 0
        current.append(line)
        count += length
    if current:
        result.append("\n".join(current))
    return result


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load_inputs():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    if manifest["dataset_commit"] != DATASET_COMMIT:
        raise ValueError("Unexpected dataset commit in manifest")
    docs = read_jsonl(DATA / "documents.jsonl")
    if len(docs) != 55 or len({d["doc_id"] for d in docs}) != 55:
        raise ValueError("Expected 55 unique documents")
    corpus = []
    for doc in docs:
        path = (RAW / doc["parsed_path"]).resolve()
        if RAW.resolve() not in path.parents or sha256(path) != doc["parsed_sha256"]:
            raise ValueError(f"Missing or changed parsed Markdown: {path}")
        corpus.append((doc["doc_id"], path.read_text(encoding="utf-8")))
    queries = read_jsonl(DATA / "validation_queries.jsonl")
    labels = read_jsonl(DATA / "validation_labels.jsonl")
    if any(set(q) != {"question_id", "question"} for q in queries):
        raise ValueError("Query files may contain only question_id and question")
    label_map = {r["question_id"]: r for r in labels}
    query_ids = [q["question_id"] for q in queries]
    if len(label_map) != len(labels) or len(set(query_ids)) != len(queries):
        raise ValueError("Duplicate validation IDs")
    if set(query_ids) != set(label_map) or not queries:
        raise ValueError("Validation queries and labels do not match")
    known_docs = {d["doc_id"] for d in docs}
    for label in labels:
        evidence = label["gold_evidence"]
        if not evidence or not {e["doc_id"] for e in evidence} <= known_docs:
            raise ValueError("Invalid validation evidence")
    return corpus, queries, label_map, manifest


def build_index(corpus, size, k1, b):
    start = time.perf_counter()
    records = []
    for doc_id, text in corpus:
        for number, chunk in enumerate(chunks(text, size)):
            records.append(
                {"doc_id": doc_id, "chunk_id": f"{doc_id}:{number}", "text": chunk}
            )
    tokens = [tokenize(record["text"]) for record in records]
    if not tokens:
        raise ValueError("Empty index")
    index = BM25Okapi(tokens, k1=k1, b=b)
    return index, records, tokens, time.perf_counter() - start


def search(index, records, question):
    scores = index.get_scores(tokenize(question))
    # Stable original chunk order breaks ties; all chunks are candidates, even at zero.
    order = np.argsort(-scores, kind="stable")
    return [{**records[i], "score": float(scores[i])} for i in order]


def score(ranked_docs, relevant):
    if not relevant:
        raise ValueError("Evidence must be nonempty")
    values = {}
    for k in (5, 10, 20):
        hits = set(ranked_docs[:k]) & relevant
        values[f"recall@{k}"] = len(hits) / len(relevant)
        values[f"all_evidence@{k}"] = float(hits == relevant)
    first = next((i for i, doc in enumerate(ranked_docs, 1) if doc in relevant), None)
    values["mrr"] = 1 / first if first else 0.0
    seen = set()
    dcg = 0.0
    for rank, doc in enumerate(ranked_docs[:5], 1):
        if doc in relevant and doc not in seen:
            dcg += 1 / math.log2(rank + 1)
            seen.add(doc)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(5, len(relevant)) + 1))
    values["ndcg@5"] = dcg / ideal
    return values


def percentile(values, percentile_value):
    return float(np.percentile(values, percentile_value))


def evaluate(index, records, queries, labels):
    timings, per_query = [], []
    for query in queries:
        start = time.perf_counter()
        ranked = search(index, records, query["question"])
        timings.append((time.perf_counter() - start) * 1000)
        relevant = {e["doc_id"] for e in labels[query["question_id"]]["gold_evidence"]}
        ranked_docs = [item["doc_id"] for item in ranked]
        per_query.append(
            {"question_id": query["question_id"], **score(ranked_docs, relevant)}
        )
    metrics = {
        key: statistics.mean(row[key] for row in per_query)
        for key in per_query[0]
        if key != "question_id"
    }
    return (
        metrics,
        per_query,
        {
            "search_p50_ms": percentile(timings, 50),
            "search_p95_ms": percentile(timings, 95),
        },
    )


def main():
    corpus, queries, labels, manifest = load_inputs()
    results, details = [], {}
    for size in SIZES:
        for k1 in K1_VALUES:
            for b in B_VALUES:
                index, records, tokens, seconds = build_index(corpus, size, k1, b)
                metrics, per_query, latency = evaluate(index, records, queries, labels)
                result = {
                    "chunk_size": size,
                    "k1": k1,
                    "b": b,
                    "chunks": len(records),
                    "oversized_chunks": sum(len(t) > size for t in tokens),
                    "index_seconds": seconds,
                    **latency,
                    **metrics,
                }
                results.append(result)
                details[(size, k1, b)] = per_query
                print(json.dumps(result), flush=True)
    # Primary metric and deterministic tie-breaks are specified before evaluation.
    results.sort(
        key=lambda r: (-r["recall@5"], -r["mrr"], r["chunk_size"], r["k1"], r["b"])
    )
    winner = results[0]
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / "configurations.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(winner))
        writer.writeheader()
        writer.writerows(results)
    key = (winner["chunk_size"], winner["k1"], winner["b"])
    with (REPORT / "best_per_query.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as stream:
        for row in details[key]:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    provenance = {
        "dataset_commit": manifest["dataset_commit"],
        "processed_manifest_sha256": sha256(DATA / "manifest.json"),
        "documents_sha256": sha256(DATA / "documents.jsonl"),
        "validation_queries_sha256": sha256(DATA / "validation_queries.jsonl"),
        "validation_labels_sha256": sha256(DATA / "validation_labels.jsonl"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "rank_bm25": "0.2.2",
        "selection": "max recall@5, then max MRR, then smaller chunk_size, k1, b",
        "validation_questions": len(queries),
        "winner": winner,
    }
    (REPORT / "summary.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    labels_plot = [f"{r['chunk_size']} / {r['k1']} / {r['b']}" for r in results]
    ax.bar(range(len(results)), [r["recall@5"] for r in results])
    ax.set_xticks(range(len(results)), labels_plot, rotation=90, fontsize=7)
    ax.set_ylabel("Document Recall@5")
    ax.set_xlabel("Chunk size / k1 / b")
    ax.set_title("BM25 validation configurations")
    fig.tight_layout()
    fig.savefig(REPORT / "validation_recall.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5))
    points = ax.scatter(
        [r["search_p95_ms"] for r in results],
        [r["recall@5"] for r in results],
        c=[r["chunk_size"] for r in results],
        cmap="viridis",
    )
    ax.set_xlabel("Search latency p95 (ms)")
    ax.set_ylabel("Document Recall@5")
    ax.set_title("Validation quality and search latency")
    fig.colorbar(points, ax=ax, label="Target chunk size (tokens)")
    fig.tight_layout()
    fig.savefig(REPORT / "quality_latency.png", dpi=160)
    plt.close(fig)
    print("WINNER", json.dumps(winner), flush=True)


if __name__ == "__main__":
    main()
