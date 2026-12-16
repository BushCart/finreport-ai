"""Compare BM25 and pretrained dense retrievers on a common page corpus."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402

from bm25_baseline import tokenize  # noqa: E402
from prepare_data import ROOT, sha256  # noqa: E402

DATA = ROOT / "data/processed"
OUTPUT = ROOT / "reports/page_retrieval"
CACHE = DATA / "page_retrieval_cache"
MODELS = {"e5": "intfloat/multilingual-e5-base", "bge_m3": "BAAI/bge-m3"}
REVISIONS = {
    "e5": "d128750597153bb5987e10b1c3493a34e5a4502a",
    "bge_m3": "5617a9f61b028005a4858fdac845db406aefb181",
}
WEIGHTS = {
    "e5": (
        "model.safetensors",
        "a18a44fad1d0b46ded15928144138cff1135d5cc8233bdd90be5f18822de09a7",
    ),
    "bge_m3": (
        "pytorch_model.bin",
        "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38",
    ),
}
K1 = (0.9, 1.5, 2.0)
B = (0.25, 0.75, 1.0)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load_inputs():
    path = DATA / "pdf_pages/chunks.jsonl"
    stats = json.loads((DATA / "pdf_pages/statistics.json").read_text(encoding="utf-8"))
    if not stats["ocr_complete"] or stats["output_sha256"]["chunks.jsonl"] != sha256(
        path
    ):
        raise ValueError("OCR corpus incomplete or chunks checksum mismatch")
    chunks = read_jsonl(path)
    if (
        len(chunks) != stats["counts"]["chunks"]
        or len({c["doc_id"] for c in chunks}) != 55
    ):
        raise ValueError("Unexpected page corpus")
    queries = read_jsonl(DATA / "validation_queries.jsonl")
    labels = read_jsonl(DATA / "validation_labels.jsonl")
    if any(set(q) != {"question_id", "question"} for q in queries):
        raise ValueError("Invalid query fields")
    by_id = {label["question_id"]: label for label in labels}
    ids = [q["question_id"] for q in queries]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or len(by_id) != len(labels)
        or set(ids) != set(by_id)
    ):
        raise ValueError("Validation queries and labels differ")
    return chunks, queries, by_id


def common_chunks(chunks, tokenizer):
    """Split long chunks with E5 offsets so both methods see the same full text."""
    out = []
    for row in chunks:
        text = row["text"]
        offsets = tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True
        )["offset_mapping"]
        if not offsets:
            raise ValueError(f"Empty tokenization for {row['chunk_id']}")
        start = 0
        for index in range(480, len(offsets), 480):
            end = offsets[index][0]
            if end <= start:
                raise ValueError("Tokenizer returned overlapping offset at split")
            out.append(
                {
                    **row,
                    "chunk_id": f"{row['chunk_id']}:s{len(out)}",
                    "text": text[start:end],
                }
            )
            start = end
        out.append(
            {**row, "chunk_id": f"{row['chunk_id']}:s{len(out)}", "text": text[start:]}
        )
    return out


def metrics(ranking, relevant):
    if not relevant:
        raise ValueError("Empty gold evidence")
    result = {}
    for k in (5, 10, 20):
        hits = set(ranking[:k]) & relevant
        result[f"recall@{k}"] = len(hits) / len(relevant)
        result[f"all_evidence@{k}"] = float(hits == relevant)
    first = next((i for i, item in enumerate(ranking, 1) if item in relevant), None)
    result["mrr"] = 1 / first if first else 0.0
    seen = set()
    dcg = 0.0
    for rank, item in enumerate(ranking[:5], 1):
        if item in relevant and item not in seen:
            dcg += 1 / math.log2(rank + 1)
            seen.add(item)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), 5) + 1))
    result["ndcg@5"] = dcg / ideal
    return result


def evaluate(chunks, queries, labels, search):
    all_scores, times = [], []
    for q in queries:
        start = time.perf_counter()
        order = search(q["question"])
        times.append((time.perf_counter() - start) * 1000)
        gold = labels[q["question_id"]]["gold_evidence"]
        docs = {e["doc_id"] for e in gold}
        pages = {(e["doc_id"], page) for e in gold for page in e["pages"]}
        ranked_docs = [chunks[i]["doc_id"] for i in order]
        ranked_pages = [(chunks[i]["doc_id"], chunks[i]["page_number"]) for i in order]
        values = {
            **{f"doc_{k}": v for k, v in metrics(ranked_docs, docs).items()},
            **{f"page_{k}": v for k, v in metrics(ranked_pages, pages).items()},
        }
        all_scores.append(values)
    return {
        **{k: statistics.mean(row[k] for row in all_scores) for k in all_scores[0]},
        "search_p50_ms": float(np.percentile(times, 50)),
        "search_p95_ms": float(np.percentile(times, 95)),
    }


def prepare_text(text, model, query=False):
    if model == "e5":
        return ("query: " if query else "passage: ") + text
    return text


def bm25_tokens(text):
    # rank-bm25 divides by zero at b=1 for zero-token documents.
    return tokenize(text) or ["\0empty"]


def encode(texts, tokenizer, model, model_key, device, batch_size=8):
    import torch
    import torch.nn.functional as functional

    values = []
    limit = 512 if model_key == "e5" else 8192
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=False,
                return_tensors="pt",
            )
            if batch["input_ids"].shape[1] > limit:
                raise ValueError(f"{model_key} input exceeds {limit} tokens")
            batch = {key: value.to(device) for key, value in batch.items()}
            hidden = model(**batch).last_hidden_state
            if model_key == "e5":
                mask = batch["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            else:
                pooled = hidden[:, 0]
            values.append(functional.normalize(pooled, p=2, dim=1).cpu().numpy())
            if len(texts) > 100 and (start // batch_size) % 100 == 0:
                print(
                    f"{model_key}: embedded "
                    f"{min(start + batch_size, len(texts))}/{len(texts)}",
                    flush=True,
                )
    return np.concatenate(values)


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bm25-only", action="store_true")
    args = parser.parse_args()

    corpus, queries, labels = load_inputs()
    model_dir = os.environ.get("FINREPORT_MODEL_DIR")

    def model_source(key):
        return str(ROOT / model_dir / key) if model_dir else MODELS[key]

    tokenizer = AutoTokenizer.from_pretrained(
        model_source("e5"), revision=REVISIONS["e5"], use_fast=True
    )
    chunks = common_chunks(corpus, tokenizer)
    texts = [row["text"] for row in chunks]
    e5_lengths = [
        len(tokenizer(prepare_text(text, "e5"), truncation=False)["input_ids"])
        for text in texts
    ]
    if max(e5_lengths) > 512:
        raise ValueError("An E5 chunk exceeds 512 tokens after splitting")
    digest = hashlib.sha256(
        json.dumps(chunks, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    results = []
    tokens = [bm25_tokens(text) for text in texts]
    for k1 in K1:
        for b in B:
            started = time.perf_counter()
            index = BM25Okapi(tokens, k1=k1, b=b)
            seconds = time.perf_counter() - started
            result = evaluate(
                chunks,
                queries,
                labels,
                lambda q, index=index: np.argsort(
                    -index.get_scores(tokenize(q)), kind="stable"
                ),
            )
            results.append(
                {
                    "model": "bm25",
                    "config": f"k1={k1},b={b}",
                    "index_seconds": seconds,
                    "gpu_peak_mb": 0.0,
                    **result,
                }
            )
            print("bm25", k1, b, flush=True)
    if args.bm25_only:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        with (OUTPUT / "bm25_configurations.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        metadata = {
            "source_chunks_sha256": sha256(DATA / "pdf_pages/chunks.jsonl"),
            "validation_queries_sha256": sha256(DATA / "validation_queries.jsonl"),
            "validation_labels_sha256": sha256(DATA / "validation_labels.jsonl"),
            "common_chunks_sha256": digest,
            "source_chunks": len(corpus),
            "common_chunks": len(chunks),
            "validation_questions": len(queries),
            "e5_revision": REVISIONS["e5"],
            "e5_max_chunk_tokens": max(e5_lengths),
            "e5_truncated_chunks": 0,
        }
        (OUTPUT / "bm25_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(range(len(results)), [r["page_recall@5"] for r in results])
        ax.set_xticks(
            range(len(results)), [r["config"] for r in results], rotation=45, ha="right"
        )
        ax.set_ylabel("Page Recall@5")
        fig.tight_layout()
        fig.savefig(OUTPUT / "bm25_page_recall.png", dpi=160)
        plt.close(fig)
        print("BM25 validation complete", flush=True)
        return
    import torch
    import transformers
    from transformers import AutoModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} torch={torch.__version__}", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    model_lengths = {}
    for key, name in MODELS.items():
        started = time.perf_counter()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if model_dir:
            weight_name, expected_hash = WEIGHTS[key]
            weight_path = ROOT / model_dir / key / weight_name
            if sha256(weight_path) != expected_hash:
                raise ValueError(f"Model weight checksum mismatch: {weight_path}")
        tokenizer = AutoTokenizer.from_pretrained(
            model_source(key), revision=REVISIONS[key], use_fast=True
        )
        lengths = [
            len(tokenizer(prepare_text(text, key), truncation=False)["input_ids"])
            for text in texts
        ]
        limit = 512 if key == "e5" else 8192
        if max(lengths) > limit:
            raise ValueError(f"{key} input exceeds {limit} tokens")
        model_lengths[key] = {"maximum": max(lengths), "limit": limit, "truncated": 0}
        model = (
            AutoModel.from_pretrained(model_source(key), revision=REVISIONS[key])
            .to(device)
            .eval()
        )
        revision = REVISIONS[key]
        cache_key = hashlib.sha256(
            f"{digest}|{name}|{revision}|{torch.__version__}|{transformers.__version__}|v1".encode()
        ).hexdigest()
        cache_path = CACHE / f"{cache_key}.npy"
        if cache_path.exists():
            vectors = np.load(cache_path, allow_pickle=False)
            cache_hit = True
        else:
            vectors = encode(
                [prepare_text(t, key) for t in texts], tokenizer, model, key, device
            )
            np.save(cache_path, vectors, allow_pickle=False)
            cache_hit = False
        if vectors.shape[0] != len(chunks) or not np.isfinite(vectors).all():
            raise ValueError("Invalid cached vectors")
        seconds = time.perf_counter() - started

        # Include question embedding and CPU cosine ranking in each search latency.
        def search(
            question, key=key, tokenizer=tokenizer, model=model, vectors=vectors
        ):
            query = encode(
                [prepare_text(question, key, query=True)], tokenizer, model, key, device
            )[0]
            return np.argsort(-(vectors @ query), kind="stable")

        search("warmup")
        result = evaluate(chunks, queries, labels, search)
        peak = torch.cuda.max_memory_allocated() / 1024**2 if device == "cuda" else 0.0
        results.append(
            {
                "model": key,
                "config": f"revision={revision};cache_hit={cache_hit}",
                "index_seconds": seconds,
                "gpu_peak_mb": peak,
                **result,
            }
        )
        print(key, result, flush=True)
        del search, model
        if device == "cuda":
            torch.cuda.empty_cache()
    # Page Recall@5 then page MRR and lexical config are fixed tie breaks.
    results.sort(
        key=lambda r: (-r["page_recall@5"], -r["page_mrr"], r["model"], r["config"])
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "configurations.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    summary = {
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "source_chunks_sha256": sha256(DATA / "pdf_pages/chunks.jsonl"),
        "validation_queries_sha256": sha256(DATA / "validation_queries.jsonl"),
        "validation_labels_sha256": sha256(DATA / "validation_labels.jsonl"),
        "common_chunks_sha256": digest,
        "source_chunks": len(corpus),
        "common_chunks": len(chunks),
        "e5_max_chunk_tokens": max(e5_lengths),
        "e5_truncated_chunks": 0,
        "model_token_lengths": model_lengths,
        "model_revisions": REVISIONS,
        "validation_questions": len(queries),
        "winner": results[0],
    }
    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    fig, ax = plt.subplots(figsize=(11, 5))
    names = [f"{r['model']} {r['config'][:20]}" for r in results]
    ax.bar(range(len(results)), [r["page_recall@5"] for r in results])
    ax.set_xticks(range(len(results)), names, rotation=65, ha="right", fontsize=7)
    ax.set_ylabel("Page Recall@5")
    fig.tight_layout()
    fig.savefig(OUTPUT / "validation_page_recall.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for model_key in ("bm25", "e5", "bge_m3"):
        group = [r for r in results if r["model"] == model_key]
        ax.scatter(
            [r["search_p95_ms"] for r in group],
            [r["page_recall@5"] for r in group],
            label=model_key,
        )
    ax.legend()
    ax.set_xlabel("Search latency p95 (ms)")
    ax.set_ylabel("Page Recall@5")
    fig.tight_layout()
    fig.savefig(OUTPUT / "quality_latency.png", dpi=160)
    plt.close(fig)
    print("WINNER", json.dumps(results[0]), flush=True)


if __name__ == "__main__":
    main()
