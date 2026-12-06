import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

from prepare_pdf_pages import (
    extract_page,
    inspect_tesseract,
    process,
    run_ocr,
    split_page,
)


class FakePage:
    def __init__(self, text):
        self.text = text

    def get_text(self, *args, **kwargs):
        return self.text


class PdfPreparationTests(unittest.TestCase):
    def test_chunks_preserve_whitespace_and_signs(self):
        text = "Выручка 2024\n−1,25 ₽  +20%\nпоследняя строка"
        parts = split_page(text, 3)
        self.assertEqual(parts, ["Выручка 2024\n−1,25", "₽  +20%\nпоследняя", "строка"])
        with self.assertRaises(ValueError):
            split_page(text, 0)
        self.assertEqual(split_page("  ", 3), [])

    def test_ocr_status_and_native_fallback(self):
        available = {"error": None, "executable": "tesseract"}
        unavailable = {"error": "missing", "executable": None}
        self.assertEqual(
            extract_page(FakePage("текст"), unavailable)["ocr_status"], "unavailable"
        )
        with patch(
            "prepare_pdf_pages.run_ocr", return_value="Распознанная сумма 100 ₽"
        ):
            result = extract_page(FakePage(""), available)
            self.assertEqual(result["extraction_method"], "tesseract")
            self.assertEqual(result["text"], "Распознанная сумма 100 ₽")
        with patch("prepare_pdf_pages.run_ocr", return_value=""):
            result = extract_page(FakePage("123"), available)
            self.assertEqual(result["ocr_status"], "empty")
            self.assertEqual(result["text"], "123")
        with patch(
            "prepare_pdf_pages.run_ocr", side_effect=subprocess.TimeoutExpired("ocr", 1)
        ):
            self.assertEqual(
                extract_page(FakePage(""), available)["ocr_status"], "error"
            )
        with patch(
            "prepare_pdf_pages.run_ocr",
            side_effect=AssertionError("OCR should not run"),
        ):
            self.assertEqual(
                extract_page(FakePage("a" * 100), available)["ocr_status"], "not_needed"
            )

    def test_missing_executable_and_language(self):
        with patch("prepare_pdf_pages.shutil.which", return_value=None):
            self.assertIn("not found", inspect_tesseract()["error"])
        version = subprocess.CompletedProcess([], 0, stdout="tesseract 5\n", stderr="")
        langs = subprocess.CompletedProcess(
            [], 0, stdout="Available languages:\neng\n", stderr=""
        )
        with patch("prepare_pdf_pages.subprocess.run", side_effect=[version, langs]):
            self.assertIn("rus", inspect_tesseract("fake")["error"])

    def test_tesseract_receives_png_and_languages(self):
        class Pixmap:
            def tobytes(self, image_format):
                assert image_format == "png"
                return b"image"

        class Page:
            def get_pixmap(self, **kwargs):
                assert kwargs["dpi"] == 200
                return Pixmap()

        completed = subprocess.CompletedProcess(
            [], 0, stdout="текст".encode(), stderr=b""
        )
        with patch("prepare_pdf_pages.subprocess.run", return_value=completed) as run:
            self.assertEqual(run_ocr(Page(), "tesseract", 200, 15), "текст")
        self.assertEqual(
            run.call_args.args[0], ["tesseract", "stdin", "stdout", "-l", "rus+eng"]
        )
        self.assertEqual(run.call_args.kwargs["input"], b"image")
        self.assertEqual(run.call_args.kwargs["timeout"], 15)

    def test_real_pdf_pages_and_chunk_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw, output = root / "raw", root / "out"
            raw.mkdir()
            pdf_path = raw / "sample.pdf"
            with pymupdf.open() as pdf:
                for text in ("alpha beta", "gamma delta"):
                    page = pdf.new_page()
                    page.insert_text((72, 72), text)
                pdf.save(pdf_path)
            registry = root / "registry.jsonl"
            registry.write_text("{}\n", encoding="utf-8")
            doc = {
                "doc_id": "bank_2024_annual",
                "pdf_path": "sample.pdf",
                "page_count": 2,
                "bank": "bank",
                "year": 2024,
                "report_type": "annual",
            }
            with patch("prepare_pdf_pages.read_registry", return_value=[doc]):
                stats = process(
                    registry,
                    raw,
                    output,
                    {"error": "missing", "executable": None},
                    min_chars=100,
                    chunk_words=1,
                )
            pages = [
                json.loads(line)
                for line in (output / "pages.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            chunks = [
                json.loads(line)
                for line in (output / "chunks.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual([p["page_number"] for p in pages], [1, 2])
            self.assertEqual(
                [c["text"] for c in chunks], ["alpha", "beta", "gamma", "delta"]
            )
            self.assertEqual([c["page_number"] for c in chunks], [1, 1, 2, 2])
            self.assertEqual(len({c["chunk_id"] for c in chunks}), 4)
            self.assertTrue(all(c["extraction_method"] == "pymupdf" for c in chunks))
            self.assertEqual(stats["counts"]["ocr_unavailable"], 2)
            self.assertFalse(stats["ocr_complete"])


if __name__ == "__main__":
    unittest.main()
