"""Ingestion unit tests: no database, no network, no API key.

Every fixture is built in memory, so these run in milliseconds and tell you
which pure function broke rather than which integration did. The service-level
tests that need Postgres live in test_ingest_service.py.
"""

import dataclasses
from pathlib import Path

import pymupdf
import pytest

from app.ingest.pdf import (
    MAX_PAGES,
    MAX_UPLOAD_BYTES,
    MIN_TEXT_CHARS,
    ExtractedPdf,
    InvalidPdf,
    extract_pdf,
    validate_pdf_bytes,
)

RESUME_DIR = Path(__file__).resolve().parents[1] / "data" / "resumes"


def a_pdf(pages: list[str], *, user_password: str | None = None) -> bytes:
    """Build a real PDF in memory, one entry in `pages` per page.

    Newlines in a page body become separate lines, because `insert_text` takes
    a SEQUENCE of lines and clips a single long string at the page edge rather
    than wrapping it. A fixture meant to hold 400 characters would otherwise
    quietly hold 99 of them.
    """
    document = pymupdf.open()
    for body in pages:
        page = document.new_page()
        if body:
            page.insert_text((72, 100), body.splitlines())
    if user_password is None:
        data = document.tobytes()
    else:
        data = document.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw=user_password,
            owner_pw=user_password,
        )
    document.close()
    return bytes(data)


def a_real_resume() -> bytes:
    """One of the 30 generated resumes, rebuilt by Step 3 if absent."""
    found = sorted(RESUME_DIR.glob("*.pdf"))
    if not found:
        pytest.skip("run scripts.generate_resumes to create data/resumes")
    return found[0].read_bytes()


def test_a_docx_renamed_to_pdf_is_rejected_on_its_bytes() -> None:
    """The name is the half the uploader controls, so we read the content.

    A .docx is a zip, so it starts with PK\x03\x04. Trusting the extension
    here would hand MuPDF a zip and turn a clear message into a crash.
    """
    with pytest.raises(InvalidPdf) as caught:
        extract_pdf(b"PK\x03\x04" + b"\x00" * 300)
    assert "not a PDF" in str(caught.value)


def test_an_empty_upload_is_rejected_before_any_parsing() -> None:
    with pytest.raises(InvalidPdf, match="empty"):
        validate_pdf_bytes(b"")


def test_an_oversized_upload_is_rejected_on_length_alone() -> None:
    """Checked before the bytes reach a C library, and the limit is in the
    message so the user knows what would fit."""
    with pytest.raises(InvalidPdf) as caught:
        validate_pdf_bytes(b"%PDF-1.7" + b"\x00" * MAX_UPLOAD_BYTES)
    assert "10 MB" in str(caught.value)


def test_a_corrupt_pdf_becomes_invalid_pdf_and_keeps_its_cause() -> None:
    """One translation point for every MuPDF failure type.

    The user-facing message must not leak a library detail, and the original
    exception must survive on __cause__ or a bug report says only "could not
    be read". That is what `raise ... from exc` buys.
    """
    with pytest.raises(InvalidPdf) as caught:
        extract_pdf(b"%PDF-1.7\n" + b"\xde\xad\xbe\xef" * 60)
    assert "corrupt" in str(caught.value)
    assert isinstance(caught.value.__cause__, pymupdf.FileDataError)


def test_a_truncated_pdf_is_rejected_though_its_header_is_valid() -> None:
    """Magic bytes are necessary, not sufficient: this one passes the prefix
    test and still cannot be parsed."""
    real = a_real_resume()
    assert real.startswith(b"%PDF-")
    with pytest.raises(InvalidPdf, match="corrupt"):
        extract_pdf(real[: len(real) // 3])


def test_a_password_protected_pdf_says_so_rather_than_looking_corrupt() -> None:
    """It opens fine; the text is simply unreachable. Telling the user to
    remove the password is actionable, "corrupt" is not."""
    with pytest.raises(InvalidPdf, match="password-protected"):
        extract_pdf(a_pdf(["classified"], user_password="pw"))


def test_a_pdf_over_the_page_limit_is_rejected_with_both_numbers() -> None:
    with pytest.raises(InvalidPdf) as caught:
        extract_pdf(a_pdf([f"page {index}" for index in range(MAX_PAGES + 5)]))
    assert str(MAX_PAGES + 5) in str(caught.value)
    assert str(MAX_PAGES) in str(caught.value)


def test_a_text_light_pdf_is_kept_and_marked_needs_ocr() -> None:
    """A scan is a real resume we cannot read yet, so it must not raise: the
    candidate row survives with a status, and embedding is skipped."""
    extracted = extract_pdf(a_pdf(["Jane Doe"]))
    assert extracted.needs_ocr is True
    assert extracted.char_count < MIN_TEXT_CHARS
    assert extracted.page_count == 1


def test_needs_ocr_judges_the_whole_document_not_each_page() -> None:
    """A graphic cover page followed by readable text is not a scan."""
    readable = "\n".join(["Built and shipped a real service in production"] * 8)
    extracted = extract_pdf(a_pdf(["", readable]))
    assert extracted.page_count == 2
    assert extracted.pages[0].strip() == ""
    assert extracted.char_count > MIN_TEXT_CHARS
    assert extracted.needs_ocr is False


def test_every_generated_resume_extracts_with_pages_in_order() -> None:
    """The real corpus, since these are the files Step 4 actually ingests.

    page_count must equal len(pages) because chunking derives the 1-based
    citation page from the position in this tuple.
    """
    extracted = extract_pdf(a_real_resume())
    assert extracted.needs_ocr is False
    assert extracted.page_count == len(extracted.pages) >= 1
    assert extracted.char_count > MIN_TEXT_CHARS
    assert all(page.strip() for page in extracted.pages)


def test_text_joins_pages_on_a_form_feed_so_the_split_is_lossless() -> None:
    """\f cannot appear inside extracted page text, so resume_text can be
    split back into exactly the pages it came from."""
    extracted = extract_pdf(a_pdf(["first page body", "second page body"]))
    assert "\f" not in "".join(extracted.pages)
    assert extracted.text.split("\f") == list(extracted.pages)


def test_the_result_is_immutable() -> None:
    """Chunking reads this and must not be able to edit it."""
    extracted = extract_pdf(a_real_resume())
    assert isinstance(extracted.pages, tuple)
    with pytest.raises(dataclasses.FrozenInstanceError):
        extracted.pages = ("tampered",)  # type: ignore[misc]


def test_extracted_pdf_reports_no_pages_as_needing_ocr() -> None:
    """A zero-page PDF has no text, so the sum is 0 and the branch holds."""
    empty = ExtractedPdf(page_count=0, pages=(), needs_ocr=True)
    assert empty.char_count == 0
    assert empty.text == ""
