"""Summarize the frozen held-out test without additional model selection."""

import csv
import json
from collections import Counter

from page_retrieval import DATA, ROOT, read_jsonl
from prepare_data import sha256

TEST = ROOT / "reports/test"


def main():
    retrieval = json.loads(
        (TEST / "retrieval/summary.json").read_text(encoding="utf-8")
    )
    rag = json.loads((TEST / "rag/summary.json").read_text(encoding="utf-8"))
    if retrieval["questions"] != 138 or rag["split"] != "test":
        raise ValueError("Incomplete held-out test")
    if any(item["questions"] != 138 for item in rag["metrics"]):
        raise ValueError("Incomplete RAG test")
    if len(rag["metrics"]) != 2 or {r["retriever"] for r in rag["metrics"]} != {
        "bm25",
        "bge_m3",
    }:
        raise ValueError("Both RAG variants are required")
    cols = [
        "model",
        "type",
        "doc_recall@5",
        "page_recall@5",
        "doc_mrr",
        "page_mrr",
        "refusal_rate",
        "answer_token_f1_proxy",
        "numeric_exact_set_match_proxy",
        "citation_reference_validity",
        "citation_gold_overlap_proxy",
        "search_p50_ms",
        "search_p95_ms",
        "latency_p50_seconds",
        "latency_p95_seconds",
    ]
    combined = []
    for row in retrieval["results"]:
        combined.append(
            {
                "model": row["model"],
                "type": "retrieval",
                **{k: row[k] for k in cols if k in row},
            }
        )
    for row in rag["metrics"]:
        combined.append(
            {
                "model": f"{row['retriever']}+qwen",
                "type": "rag",
                **{k: row[k] for k in cols if k in row},
            }
        )
    with (TEST / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=cols)
        writer.writeheader()
        writer.writerows(combined)

    labels = {row["question_id"]: row for row in read_jsonl(DATA / "test_labels.jsonl")}
    expected_ids = [
        row["question_id"] for row in read_jsonl(DATA / "test_queries.jsonl")
    ]
    if len(expected_ids) != 138 or len(set(expected_ids)) != 138:
        raise ValueError("Invalid test query IDs")
    pages = {
        (r["doc_id"], r["page_number"]): r
        for r in read_jsonl(DATA / "pdf_pages/pages.jsonl")
    }
    analysis = {
        "question_count": len(labels),
        "missing_gold_pages_in_corpus": retrieval["missing_gold_pages_in_corpus"],
        "retrieval": {},
        "rag": {},
    }
    for name in ("markdown_bm25", "page_bm25", "e5", "bge_m3"):
        rows = read_jsonl(TEST / f"retrieval/{name}_per_question.jsonl")
        if [row["question_id"] for row in rows] != expected_ids:
            raise ValueError(f"Incomplete or reordered retrieval results: {name}")
        section = {"document_misses_at_5": sum(r["doc_recall@5"] == 0 for r in rows)}
        if name != "markdown_bm25":
            section["questions_missing_any_gold_page_at_5"] = sum(
                r["page_all_evidence@5"] == 0 for r in rows
            )
            section["questions_missing_all_gold_pages_at_5"] = sum(
                r["page_recall@5"] == 0 for r in rows
            )
            group = Counter()
            for row in rows:
                refs = row["gold_pages"]
                any_ocr = any(
                    pages[(doc, number)]["extraction_method"] == "tesseract"
                    for doc, number in refs
                )
                label = "ocr_evidence" if any_ocr else "native_evidence"
                group[f"{label}_questions"] += 1
                group[f"{label}_all_evidence_miss_at_5"] += int(
                    row["page_all_evidence@5"] == 0
                )
            section.update(group)
        analysis["retrieval"][name] = section
    for name in ("bm25", "bge_m3"):
        rows = read_jsonl(TEST / f"rag/{name}_answers.jsonl")
        if [row["question_id"] for row in rows] != expected_ids:
            raise ValueError(f"Incomplete RAG answers: {name}")
        analysis["rag"][name] = {
            "answers": sum(r["status"] == "answer" for r in rows),
            "refusals": sum(r["status"] == "refuse" for r in rows),
            "validation_failures": sum(bool(r["validation_error"]) for r in rows),
            "answer_without_gold_page_citation": sum(
                r["status"] == "answer"
                and not r["automatic_proxies"]["citation_gold_overlap_proxy"]
                for r in rows
            ),
            "no_gold_page_in_context": sum(
                not (
                    {(x["doc_id"], x["page_number"]) for x in r["retrieved_contexts"]}
                    & {
                        (e["doc_id"], p)
                        for e in labels[r["question_id"]]["gold_evidence"]
                        for p in e["pages"]
                    }
                )
                for r in rows
            ),
        }
    analysis["limitations"] = [
        "Gold citation overlap and numeric matching are proxies, "
        "not expert correctness.",
        "The 90% supported-citation hypothesis needs expert review.",
        "The 30% task-time hypothesis needs a manual baseline and user study.",
    ]
    analysis["retrieval_summary_sha256"] = sha256(TEST / "retrieval/summary.json")
    analysis["rag_summary_sha256"] = sha256(TEST / "rag/summary.json")
    (TEST / "error_analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    frozen = json.loads((TEST / "frozen_config.json").read_text(encoding="utf-8"))
    recall_target = frozen["hypotheses"]["page_recall_at_5"]
    latency_target = frozen["hypotheses"]["rag_latency_p95_seconds"]
    targets = {
        "page_recall_at_5": {
            "target": recall_target,
            "results": {
                row["model"]: {
                    "value": row["page_recall@5"],
                    "reached": row["page_recall@5"] >= recall_target,
                }
                for row in retrieval["results"]
                if "page_recall@5" in row
            },
            "markdown_bm25": "not measurable: no verified page alignment",
        },
        "rag_latency_p95_seconds": {
            "target_max": latency_target,
            "results": {
                row["retriever"]: {
                    "value": row["latency_p95_seconds"],
                    "reached": row["latency_p95_seconds"] <= latency_target,
                }
                for row in rag["metrics"]
            },
        },
        "supported_citations_90_percent": "not assessed: expert review required",
        "answer_correctness_vs_manual": (
            "not assessed: expert and manual baseline required"
        ),
        "numeric_accuracy_vs_manual": (
            "not assessed: expert and manual baseline required"
        ),
        "task_success_vs_manual": "not assessed: expert and manual baseline required",
        "median_task_time_30_percent_improvement": (
            "not assessed: user study and manual baseline required"
        ),
    }
    (TEST / "targets.json").write_text(
        json.dumps(targets, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(analysis, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
