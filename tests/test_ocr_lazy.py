"""OCR is optional: easyocr is imported and its Reader built only when OCR is used."""

import subprocess
import sys
import types
from pathlib import Path

import pytest

import qgen.extraction.text_extraction as text_extraction
from qgen.config import Settings
from qgen.extraction.text_extraction import OcrUnavailableError, get_ocr_reader, pdfs_to_text

REPO_ROOT = Path(__file__).resolve().parent.parent
EKO_PDF = Path(__file__).resolve().parent / "fixtures" / "eko.pdf"


def _run_python(code):
    return subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )


def test_import_does_not_import_easyocr():
    result = _run_python(
        "import sys\n"
        "import qgen.extraction.text_extraction\n"
        "assert 'easyocr' not in sys.modules, 'easyocr imported at module import'\n"
        "assert 'cv2' not in sys.modules, 'cv2 imported at module import'\n"
    )
    assert result.returncode == 0, result.stderr


def test_import_works_without_easyocr():
    # sys.modules[name] = None makes `import easyocr` fail like a missing package.
    result = _run_python(
        "import sys\n"
        "sys.modules['easyocr'] = None\n"
        "import qgen.extraction.text_extraction as t\n"
        "assert t.ocr_available() is False\n"
        "segments = t.pdfs_to_text([r'%s'], ocr=False)\n"
        "assert segments\n" % EKO_PDF
    )
    assert result.returncode == 0, result.stderr


@pytest.fixture
def fresh_reader(monkeypatch):
    monkeypatch.setattr(text_extraction, "_ocr_reader", None)


def test_ocr_without_easyocr_raises_clear_error(monkeypatch, fresh_reader):
    monkeypatch.setitem(sys.modules, "easyocr", None)
    with pytest.raises(OcrUnavailableError, match="easyocr is not installed"):
        pdfs_to_text([str(EKO_PDF)], ocr=True)
    with pytest.raises(OcrUnavailableError):
        get_ocr_reader()


def test_ocr_default_comes_from_settings(monkeypatch, fresh_reader):
    monkeypatch.setitem(sys.modules, "easyocr", None)
    with pytest.raises(OcrUnavailableError):
        pdfs_to_text([str(EKO_PDF)], settings=Settings.model_construct(ocr_enabled=True))
    assert pdfs_to_text([str(EKO_PDF)], settings=Settings.model_construct(ocr_enabled=False))


def test_reader_is_created_once_on_first_use(monkeypatch, fresh_reader):
    created = []

    class FakeReader:
        def __init__(self, languages, gpu):
            created.append((languages, gpu))

    fake = types.ModuleType("easyocr")
    fake.Reader = FakeReader
    monkeypatch.setitem(sys.modules, "easyocr", fake)

    assert created == []
    first = get_ocr_reader()
    second = get_ocr_reader()
    assert first is second
    assert created == [(["sk", "en"], False)]


def test_no_ocr_does_not_create_reader(monkeypatch, fresh_reader):
    def fail():
        raise AssertionError("OCR reader must not be created when ocr=False")

    monkeypatch.setattr(text_extraction, "get_ocr_reader", fail)
    assert pdfs_to_text([str(EKO_PDF)], ocr=False)
    assert text_extraction._ocr_reader is None


def _pdf_with_images(path, pages=3):
    """PDF with one text line per page and the same PNG image on every page (one xref)."""
    import pymupdf

    doc = pymupdf.open()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 40), False)
    pix.clear_with(200)
    xref = 0
    for number in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"Strana textu {number + 1}")
        rect = pymupdf.Rect(72, 100, 172, 200)
        xref = page.insert_image(rect, pixmap=pix) if not xref else page.insert_image(rect, xref=xref)
    doc.save(str(path))
    return str(path)


def test_ocr_reads_a_repeated_image_once(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(text_extraction, "ensure_ocr_available", lambda: None)
    monkeypatch.setattr(text_extraction, "ocr_image", lambda data, languages=None: calls.append(1) or "TEXT Z OBRAZKA")
    segments = pdfs_to_text([_pdf_with_images(tmp_path / "a.pdf")], ocr=True)
    assert len(calls) == 1
    assert all("[OCR OBRÁZOK 1]\nTEXT Z OBRAZKA" in s["text"] for s in segments)


def test_ocr_error_on_one_image_does_not_fail_the_document(monkeypatch, tmp_path):
    def broken(data, languages=None):
        raise ValueError("cannot read")

    monkeypatch.setattr(text_extraction, "ensure_ocr_available", lambda: None)
    monkeypatch.setattr(text_extraction, "ocr_image", broken)
    segments = pdfs_to_text([_pdf_with_images(tmp_path / "a.pdf", pages=2)], ocr=True)
    assert [s["page"] for s in segments] == [1, 2]
    assert all("[OCR" not in s["text"] and "Strana textu" in s["text"] for s in segments)


def test_ocr_image_undecodable_bytes_give_no_text(monkeypatch):
    pytest.importorskip("cv2")
    monkeypatch.setattr(text_extraction, "get_ocr_reader", lambda: pytest.fail("reader must not be used"))
    assert text_extraction.ocr_image(b"not an image") == ""


def test_ocr_languages_come_from_settings(monkeypatch, tmp_path):
    """QGEN_OCR_LANGUAGES (e.g. sk,cs,en for Czech scans) reaches the OCR reader."""
    seen = []
    monkeypatch.setattr(text_extraction, "ensure_ocr_available", lambda: None)
    monkeypatch.setattr(text_extraction, "ocr_image", lambda data, languages=None: seen.append(languages) or "T")
    settings = Settings.model_construct(ocr_enabled=True, ocr_languages="sk, cs,en")
    pdfs_to_text([_pdf_with_images(tmp_path / "a.pdf")], settings=settings)
    assert seen and all(languages == ["sk", "cs", "en"] for languages in seen)


def test_ocr_reader_per_language_list(monkeypatch):
    created = []
    monkeypatch.setattr(text_extraction, "_create_reader", lambda languages: created.append(tuple(languages)) or object())
    monkeypatch.setattr(text_extraction, "_ocr_reader", None)
    monkeypatch.setattr(text_extraction, "_ocr_readers", {})
    default = get_ocr_reader()
    assert get_ocr_reader(["sk", "en"]) is default
    czech = get_ocr_reader(["sk", "cs", "en"])
    assert get_ocr_reader(("sk", "cs", "en")) is czech and czech is not default
    assert created == [("sk", "en"), ("sk", "cs", "en")]
