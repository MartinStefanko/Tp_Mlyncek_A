import importlib.util
import logging
import os
import threading

import pymupdf
import numpy as np
from pypdf import PdfReader

from qgen.progress import STAGE_EXTRACT, report_progress

ZNAKY = "ˇ´`^~˝˚’'"
OCR_LANGUAGES = ['sk', 'en']  # default; QGEN_OCR_LANGUAGES (settings.ocr_languages) overrides it


class OcrUnavailableError(RuntimeError):
    """OCR was requested, but easyocr is not installed (image built without OCR)."""


logger = logging.getLogger(__name__)

_ocr_reader = None  # reader of OCR_LANGUAGES
_ocr_readers = {}  # other language lists: tuple(languages) -> reader
_ocr_lock = threading.Lock()


def ocr_available() -> bool:
    return importlib.util.find_spec("easyocr") is not None


def ensure_ocr_available() -> None:
    if not ocr_available():
        raise OcrUnavailableError(
            "OCR was requested (ocr=true), but easyocr is not installed. "
            "Install easyocr or run without OCR."
        )


def _create_reader(languages):
    try:
        import easyocr
    except ImportError as e:
        raise OcrUnavailableError(
            "OCR was requested (ocr=true), but easyocr is not installed. "
            "Install easyocr or run without OCR."
        ) from e
    return easyocr.Reader(list(languages), gpu=False)


def get_ocr_reader(languages=None):
    """easyocr.Reader, created on first use, once per process and language list.

    languages: e.g. ["sk", "cs", "en"]; None = OCR_LANGUAGES.
    """
    global _ocr_reader
    if languages is not None and list(languages) != OCR_LANGUAGES:
        key = tuple(languages)
        if key not in _ocr_readers:
            with _ocr_lock:
                if key not in _ocr_readers:
                    _ocr_readers[key] = _create_reader(key)
        return _ocr_readers[key]
    if _ocr_reader is None:
        with _ocr_lock:
            if _ocr_reader is None:
                _ocr_reader = _create_reader(OCR_LANGUAGES)
    return _ocr_reader


def ocr_image(img_bytes, languages=None):
    import cv2

    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None:  # format OpenCV cannot decode (e.g. JBIG2, JPX): no text instead of a failed job
        return ""
    result = get_ocr_reader(languages).readtext(img, detail=0, paragraph=True)
    return "\n".join(result).strip()


def pdf_to_text(pdf_cesta: str, source_id=None, source_name=None, ocr=False, on_page=None, ocr_languages=None):
    reader_pdf = PdfReader(pdf_cesta)
    doc_fitz = pymupdf.open(pdf_cesta) if ocr else None
    source_name = source_name or os.path.basename(pdf_cesta)

    segmenty = []
    ocr_cache = {}  # xref -> text; the same image (logo, header) is read once per document

    for i, page in enumerate(reader_pdf.pages, start=1):
        text = page.extract_text() or ""
        text = text.translate(str.maketrans("", "", ZNAKY)).strip()

        if source_id:
            blok = f"Dokument {source_id}: {source_name}\nStrana {i}\n{text}"
        else:
            blok = f"Strana {i}\n{text}"

        if ocr:
            page_fitz = doc_fitz[i - 1]
            images = page_fitz.get_images(full=True)

            for idx, img_info in enumerate(images, start=1):
                xref = img_info[0]
                if xref not in ocr_cache:
                    try:
                        base_image = doc_fitz.extract_image(xref)
                        ocr_cache[xref] = ocr_image(base_image["image"], ocr_languages) if base_image else ""
                    except OcrUnavailableError:
                        raise
                    except Exception as error:  # one broken image must not fail the whole document
                        logger.warning("OCR skipped an image on page %d (%s)", i, type(error).__name__)
                        ocr_cache[xref] = ""
                ocr_text = ocr_cache[xref]

                if ocr_text:
                    blok += f"\n\n[OCR OBRÁZOK {idx}]\n{ocr_text}"

        segmenty.append(
            {
                "page": i,
                "source_id": source_id,
                "source_name": source_name,
                "text": blok,
            }
        )
        if on_page is not None:
            on_page()

    return segmenty


def pdfs_to_text(pdf_subory, ocr=None, progress_callback=None, settings=None):
    """Extract pages of all PDFs. ocr=None means QGEN_OCR_ENABLED of `settings` (default false).

    The caller passes `ocr` or its `settings`; this module does not read the configuration.
    """
    if ocr is None:
        if settings is None:
            raise TypeError("pdfs_to_text needs `ocr` or `settings` (QGEN_OCR_ENABLED).")
        ocr = settings.ocr_enabled
    ocr_languages = settings.ocr_language_list if settings is not None else None
    if ocr:
        ensure_ocr_available()

    pdf_list = []
    for pdf_info in pdf_subory:
        if isinstance(pdf_info, dict):
            pdf_list.append((pdf_info.get("path"), pdf_info.get("name")))
        else:
            pdf_cesta = str(pdf_info)
            pdf_list.append((pdf_cesta, os.path.basename(pdf_cesta)))

    total_pages = 0
    if progress_callback is not None:
        total_pages = sum(len(PdfReader(pdf_cesta).pages) for pdf_cesta, _ in pdf_list)
    done = 0
    report_progress(progress_callback, STAGE_EXTRACT, done, total_pages)

    def page_done():
        nonlocal done
        done += 1
        report_progress(progress_callback, STAGE_EXTRACT, done, total_pages)

    segmenty = []
    for index, (pdf_cesta, source_name) in enumerate(pdf_list, start=1):
        source_id = f"D{index}"
        segmenty.extend(
            pdf_to_text(
                pdf_cesta,
                source_id=source_id,
                source_name=source_name,
                ocr=ocr,
                on_page=page_done,
                ocr_languages=ocr_languages,
            )
        )
    return segmenty
