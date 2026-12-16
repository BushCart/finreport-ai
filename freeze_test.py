"""Record validation-selected parameters before evaluating the held-out test."""

import hashlib
import json

from page_retrieval import REVISIONS, ROOT
from prepare_data import sha256
from rag_experiment import LLM_FILES, LLM_REVISION, SYSTEM

OUTPUT = ROOT / "reports/test/frozen_config.json"


def freeze():
    paths = {
        "markdown_validation": ROOT / "reports/bm25/summary.json",
        "page_validation": ROOT / "reports/page_retrieval/summary.json",
        "rag_validation": ROOT / "reports/rag/summary.json",
    }
    source = {
        key: json.loads(path.read_text(encoding="utf-8")) for key, path in paths.items()
    }
    md, page, rag = (source[key] for key in paths)
    md_winner = md["winner"]
    page_winner = page["winner"]
    if (md_winner["chunk_size"], md_winner["k1"], md_winner["b"]) != (512, 1.5, 0.25):
        raise ValueError("Markdown validation winner differs from expected")
    if (page_winner["model"], page_winner["config"]) != ("bm25", "k1=2.0,b=0.25"):
        raise ValueError("Page validation winner differs from expected")
    prompt_hash = hashlib.sha256(SYSTEM.encode("utf-8")).hexdigest()
    if rag["system_prompt_sha256"] != prompt_hash or rag["revision"] != LLM_REVISION:
        raise ValueError("RAG prompt or model differs from validation")
    if (
        rag["top_k"],
        rag["context_tokens"],
        rag["output_tokens"],
        rag["temperature"],
        rag["seed"],
    ) != (5, 4096, 384, 0, 42):
        raise ValueError("RAG parameters differ from validation")
    if page["model_revisions"] != REVISIONS or rag["model_sha256"] != LLM_FILES:
        raise ValueError("Model revisions or weight hashes differ")
    if rag["retrieval_corpus_sha256"] != page["common_chunks_sha256"]:
        raise ValueError("Validation corpus mismatch")
    frozen = {
        "selection": "Fixed from validation; no test-based tuning",
        "validation_artifact_sha256": {
            key: sha256(path) for key, path in paths.items()
        },
        "markdown_bm25": {"chunk_size": 512, "k1": 1.5, "b": 0.25},
        "page_bm25": {"k1": 2.0, "b": 0.25},
        "model_revisions": REVISIONS,
        "page_corpus_sha256": page["common_chunks_sha256"],
        "qwen_revision": LLM_REVISION,
        "qwen_weights_sha256": LLM_FILES,
        "rag": {
            "top_k": 5,
            "context_tokens": 4096,
            "input_cap": 3400,
            "output_tokens": 384,
            "temperature": 0,
            "seed": 42,
            "prompt_sha256": prompt_hash,
        },
        "hypotheses": {
            "page_recall_at_5": 0.85,
            "rag_latency_p95_seconds": 15,
            "supported_citations_share": 0.90,
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(frozen, ensure_ascii=False, indent=2) + "\n"
    if OUTPUT.exists() and OUTPUT.read_text(encoding="utf-8") != encoded:
        raise ValueError("Existing frozen parameters differ; refusing to overwrite")
    OUTPUT.write_text(encoded, encoding="utf-8")
    return frozen


if __name__ == "__main__":
    print(json.dumps(freeze(), ensure_ascii=False, indent=2))
