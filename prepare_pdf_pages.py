"""Extract a page-bound PDF corpus, optionally using Tesseract for weak pages."""

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pymupdf

from prepare_data import DATASET_COMMIT, ROOT, sha256

REGISTRY = ROOT / "data/processed/documents.jsonl"
RAW = ROOT / "data/raw/financial_qa"
OUTPUT = ROOT / "data/processed/pdf_pages"
MIN_CHARS = 100
DPI = 200
CHUNK_WORDS = 256
OCR_TIMEOUT = 120
LANGUAGES = ("rus", "eng")


def inspect_tesseract(executable=None):
    executable = str(executable) if executable else shutil.which("tesseract")
    result = {"executable": executable, "version": None, "languages": [], "error": None}
    if not executable:
        result["error"] = "Tesseract executable not found"
        return result
    try:
        version = subprocess.run(
            [executable, "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        langs = subprocess.run(
            [executable, "--list-langs"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        result["version"] = (version.stdout or version.stderr).splitlines()[0]
        result["languages"] = sorted(langs.stdout.splitlines()[1:])
        missing = sorted(set(LANGUAGES) - set(result["languages"]))
        if missing:
            result["error"] = f"Missing Tesseract languages: {', '.join(missing)}"
    except (OSError, subprocess.SubprocessError, IndexError) as exc:
        result["error"] = f"Tesseract check failed: {exc}"
    return result


def split_page(text, max_words):
    """Split on whitespace at word boundaries, retaining internal layout."""
    if max_words < 1:
        raise ValueError("Chunk size must be positive")
    words = list(re.finditer(r"\S+", text))
    return [
        text[words[start].start() : words[min(start + max_words, len(words)) - 1].end()]
        for start in range(0, len(words), max_words)
    ]


def run_ocr(page, executable, dpi, timeout):
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
    result = subprocess.run(
        [executable, "stdin", "stdout", "-l", "+".join(LANGUAGES)],
        input=pix.tobytes("png"),
        capture_output=True,
        timeout=timeout,
        check=True,
    )
    return result.stdout.decode("utf-8").strip()


def extract_page(page, ocr_info, min_chars=MIN_CHARS, dpi=DPI, timeout=OCR_TIMEOUT):
    native = page.get_text("text", sort=True).strip()
    record = {
        "native_characters": len(native),
        "ocr_candidate": len(native) < min_chars,
        "ocr_status": "not_needed",
        "ocr_error": None,
        "extraction_method": "pymupdf",
        "text": native,
    }
    if not record["ocr_candidate"]:
        return record
    if ocr_info["error"]:
        record["ocr_status"] = "unavailable"
        record["ocr_error"] = ocr_info["error"]
        return record
    try:
        text = run_ocr(page, ocr_info["executable"], dpi, timeout)
        if not text:
            record["ocr_status"] = "empty"
            record["ocr_error"] = "Tesseract returned empty text"
        elif len(text) < len(native):
            record["ocr_status"] = "shorter_than_native"
            record["ocr_error"] = "Tesseract output shorter than native text"
        else:
            record["text"] = text
            record["extraction_method"] = "tesseract"
            record["ocr_status"] = "success"
    except (
        OSError,
        subprocess.SubprocessError,
        UnicodeError,
        RuntimeError,
        ValueError,
    ) as exc:
        record["ocr_status"] = "error"
        if isinstance(exc, subprocess.CalledProcessError):
            error = exc.stderr.decode("utf-8", errors="replace").strip()
            record["ocr_error"] = f"Tesseract exit {exc.returncode}: {error[:500]}"
        else:
            record["ocr_error"] = str(exc)[:500]
    return record


def read_registry(path, raw):
    docs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(docs) != 55 or len({doc["doc_id"] for doc in docs}) != 55:
        raise ValueError("Expected 55 unique documents")
    for doc in docs:
        path = (raw / doc["pdf_path"]).resolve()
        if raw.resolve() not in path.parents or not path.is_file():
            raise ValueError(f"Invalid PDF path: {path}")
        if sha256(path) != doc["pdf_sha256"]:
            raise ValueError(f"PDF checksum mismatch: {path}")
    return docs


def jsonline(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False) + "\n")


def process(
    registry,
    raw,
    output,
    ocr_info,
    min_chars=MIN_CHARS,
    dpi=DPI,
    chunk_words=CHUNK_WORDS,
):
    started = time.perf_counter()
    docs = read_registry(registry, raw)
    output = output.resolve()
    if output == raw.resolve() or raw.resolve() in output.parents:
        raise ValueError("Output must be outside raw dataset")
    output.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    doc_stats = []
    pages_path = output / "pages.jsonl"
    chunks_path = output / "chunks.jsonl"
    with (
        pages_path.open("w", encoding="utf-8", newline="\n") as page_file,
        chunks_path.open("w", encoding="utf-8", newline="\n") as chunk_file,
    ):
        for doc in docs:
            doc_start = time.perf_counter()
            local = Counter()
            pdf_path = raw / doc["pdf_path"]
            with pymupdf.open(pdf_path) as pdf:
                if pdf.page_count != doc["page_count"]:
                    raise ValueError(f"PDF page count mismatch: {pdf_path}")
                for page_number, page in enumerate(pdf, 1):
                    try:
                        extracted = extract_page(page, ocr_info, min_chars, dpi)
                    except (RuntimeError, ValueError) as exc:
                        extracted = {
                            "native_characters": 0,
                            "ocr_candidate": False,
                            "ocr_status": "native_error",
                            "ocr_error": str(exc)[:500],
                            "extraction_method": "failed",
                            "text": "",
                        }
                    text = extracted.pop("text")
                    meta = {
                        "doc_id": doc["doc_id"],
                        "page_number": page_number,
                        "year": doc["year"],
                        "bank": doc["bank"],
                        "report_type": doc["report_type"],
                        "extraction_method": extracted["extraction_method"],
                    }
                    jsonline(
                        page_file,
                        {**meta, **extracted, "characters": len(text), "text": text},
                    )
                    for index, chunk in enumerate(split_page(text, chunk_words)):
                        jsonline(
                            chunk_file,
                            {
                                **meta,
                                "chunk_id": f"{doc['doc_id']}:p{page_number}:c{index}",
                                "text": chunk,
                            },
                        )
                        local["chunks"] += 1
                    local["pages"] += 1
                    local[f"ocr_{extracted['ocr_status']}"] += 1
                    local["ocr_candidates"] += int(extracted["ocr_candidate"])
                    local["empty_final_pages"] += int(not text)
                    local["short_final_pages"] += int(len(text) < min_chars)
                    local["native_empty_pages"] += int(
                        extracted["native_characters"] == 0
                    )
                    local["native_short_pages"] += int(
                        extracted["native_characters"] < min_chars
                    )
            counts.update(local)
            doc_stats.append(
                {
                    "doc_id": doc["doc_id"],
                    **dict(local),
                    "seconds": time.perf_counter() - doc_start,
                }
            )
            print(
                f"{doc['doc_id']}: {local['pages']} pages, "
                f"{local['ocr_candidates']} OCR candidates",
                flush=True,
            )
    stats = {
        "dataset_commit": DATASET_COMMIT,
        "registry_sha256": sha256(registry),
        "pymupdf_version": pymupdf.VersionBind,
        "documents": len(docs),
        "min_native_characters": min_chars,
        "ocr_dpi": dpi,
        "ocr_languages": list(LANGUAGES),
        "ocr_timeout_seconds": OCR_TIMEOUT,
        "chunk_max_whitespace_tokens": chunk_words,
        "tesseract": ocr_info,
        "counts": dict(counts),
        "ocr_complete": not any(
            counts[x]
            for x in (
                "ocr_unavailable",
                "ocr_empty",
                "ocr_shorter_than_native",
                "ocr_error",
                "ocr_native_error",
            )
        ),
        "seconds": time.perf_counter() - started,
        "output_sha256": {
            "pages.jsonl": sha256(pages_path),
            "chunks.jsonl": sha256(chunks_path),
        },
        "documents_detail": doc_stats,
    }
    (output / "statistics.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tesseract", help="Path to Tesseract executable")
    parser.add_argument(
        "--require-ocr",
        action="store_true",
        help="Fail if OCR is unavailable or incomplete",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    info = inspect_tesseract(args.tesseract)
    print(json.dumps(info, ensure_ascii=False), flush=True)
    if info["error"] and args.require_ocr:
        sys.exit(f"OCR unavailable: {info['error']}")
    stats = process(REGISTRY, RAW, args.output, info)
    print(
        json.dumps(
            {
                "counts": stats["counts"],
                "seconds": stats["seconds"],
                "ocr_complete": stats["ocr_complete"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if not stats["ocr_complete"] and args.require_ocr:
        sys.exit("OCR incomplete; inspect statistics.json and pages.jsonl")


if __name__ == "__main__":
    main()
