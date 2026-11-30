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
    MAX_BYTES,
    MAX_PAGES,
    MIN_TEXT_CHARS,
    InvalidPdf,
    ParsedPdf,
    parse_pdf,
    sha256_hex,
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
        parse_pdf(b"PK\x03\x04" + b"\x00" * 300)
    assert "not a PDF" in str(caught.value)


def test_an_empty_upload_is_rejected_before_any_parsing() -> None:
    with pytest.raises(InvalidPdf, match="empty"):
        validate_pdf_bytes(b"")


def test_an_oversized_upload_is_rejected_on_length_alone() -> None:
    """Checked before the bytes reach a C library, and the limit is in the
    message so the user knows what would fit."""
    with pytest.raises(InvalidPdf) as caught:
        validate_pdf_bytes(b"%PDF-1.7" + b"\x00" * MAX_BYTES)
    assert "10 MB" in str(caught.value)


def test_a_corrupt_pdf_becomes_invalid_pdf_and_keeps_its_cause() -> None:
    """One translation point for every MuPDF failure type.

    The user-facing message must not leak a library detail, and the original
    exception must survive on __cause__ or a bug report says only "could not
    be read". That is what `raise ... from exc` buys.
    """
    with pytest.raises(InvalidPdf) as caught:
        parse_pdf(b"%PDF-1.7\n" + b"\xde\xad\xbe\xef" * 60)
    assert "corrupt" in str(caught.value)
    assert isinstance(caught.value.__cause__, pymupdf.FileDataError)


def test_a_truncated_pdf_is_rejected_though_its_header_is_valid() -> None:
    """Magic bytes are necessary, not sufficient: this one passes the prefix
    test and still cannot be parsed."""
    real = a_real_resume()
    assert real.startswith(b"%PDF-")
    with pytest.raises(InvalidPdf, match="corrupt"):
        parse_pdf(real[: len(real) // 3])


def test_a_password_protected_pdf_says_so_rather_than_looking_corrupt() -> None:
    """It opens fine; the text is simply unreachable. Telling the user to
    remove the password is actionable, "corrupt" is not."""
    with pytest.raises(InvalidPdf, match="password-protected"):
        parse_pdf(a_pdf(["classified"], user_password="pw"))


def test_a_pdf_over_the_page_limit_is_rejected_with_both_numbers() -> None:
    with pytest.raises(InvalidPdf) as caught:
        parse_pdf(a_pdf([f"page {index}" for index in range(MAX_PAGES + 5)]))
    assert str(MAX_PAGES + 5) in str(caught.value)
    assert str(MAX_PAGES) in str(caught.value)


def test_a_text_light_pdf_is_kept_and_marked_needs_ocr() -> None:
    """A scan is a real resume we cannot read yet, so it must not raise: the
    candidate row survives with a status, and embedding is skipped."""
    extracted = parse_pdf(a_pdf(["Jane Doe"]))
    assert extracted.needs_ocr is True
    assert extracted.char_count < MIN_TEXT_CHARS
    assert extracted.page_count == 1


def test_needs_ocr_judges_the_whole_document_not_each_page() -> None:
    """A graphic cover page followed by readable text is not a scan."""
    readable = "\n".join(["Built and shipped a real service in production"] * 8)
    extracted = parse_pdf(a_pdf(["", readable]))
    assert extracted.page_count == 2
    assert extracted.pages[0].strip() == ""
    assert extracted.char_count > MIN_TEXT_CHARS
    assert extracted.needs_ocr is False


def test_every_generated_resume_extracts_with_pages_in_order() -> None:
    """The real corpus, since these are the files Step 4 actually ingests.

    page_count must equal len(pages) because chunking derives the 1-based
    citation page from the position in this tuple.
    """
    extracted = parse_pdf(a_real_resume())
    assert extracted.needs_ocr is False
    assert extracted.page_count == len(extracted.pages) >= 1
    assert extracted.char_count > MIN_TEXT_CHARS
    assert all(page.strip() for page in extracted.pages)


def test_text_joins_pages_on_a_form_feed_so_the_split_is_lossless() -> None:
    """\f cannot appear inside extracted page text, so resume_text can be
    split back into exactly the pages it came from."""
    extracted = parse_pdf(a_pdf(["first page body", "second page body"]))
    assert "\f" not in "".join(extracted.pages)
    assert extracted.text.split("\f") == list(extracted.pages)


def test_the_result_is_immutable() -> None:
    """Chunking reads this and must not be able to edit it."""
    extracted = parse_pdf(a_real_resume())
    assert isinstance(extracted.pages, tuple)
    with pytest.raises(dataclasses.FrozenInstanceError):
        extracted.pages = ("tampered",)  # type: ignore[misc]


def test_parsed_pdf_reports_no_pages_as_needing_ocr() -> None:
    """A zero-page PDF has no text, so every derived value holds at the edge."""
    empty = ParsedPdf(pages=())
    assert empty.page_count == 0
    assert empty.char_count == 0
    assert empty.text == ""
    assert empty.needs_ocr is True


def test_page_count_is_derived_so_it_cannot_disagree_with_pages() -> None:
    """The reason page_count is a property and not a field.

    `candidates.page_count` is written from this while `pages` decides the
    citation page, so a stored count that drifted from len(pages) would
    mislabel which page a piece of evidence came from. Deriving it makes the
    disagreement unrepresentable rather than merely unlikely.
    """
    assert ParsedPdf(pages=()).page_count == 0
    assert ParsedPdf(pages=("one",)).page_count == 1
    assert ParsedPdf(pages=("one", "two", "three")).page_count == 3

    from_file = parse_pdf(a_pdf(["first", "second"]))
    assert from_file.page_count == len(from_file.pages) == 2


def test_char_count_ignores_whitespace_a_scan_emits_for_layout() -> None:
    """Counting raw length would let a page of newlines clear MIN_TEXT_CHARS.

    A scanned page is rarely empty: it carries spaces and newlines from its
    image boxes. Those are not text, so they must not buy their way past the
    needs_ocr threshold.
    """
    whitespace_only = ParsedPdf(pages=(" " * 400 + "\n" * 100,))
    assert whitespace_only.char_count == 0
    assert whitespace_only.needs_ocr is True


def test_a_dataclass_field_and_a_property_of_one_name_cannot_coexist() -> None:
    """Guards the trap that broke this module once.

    Declaring `page_count: int` as a field AND defining a property of the same
    name makes the property object that field's default. The field then counts
    as defaulted, the next undefaulted field follows it, and class creation
    fails with a message that names neither the property nor the cause. This
    reproduces it so the comment in pdf.py stays honest.
    """
    with pytest.raises(TypeError, match="non-default argument"):

        @dataclasses.dataclass
        class Broken:
            count: int
            items: tuple[str, ...]

            @property
            def count(self) -> int:  # type: ignore[no-redef]
                return len(self.items)


def test_a_structurally_valid_pdf_with_no_pages_is_rejected() -> None:
    """A PDF whose page tree is empty opens cleanly, so only an explicit check
    catches it.

    PyMuPDF refuses to SAVE a zero-page document, so this fixture is written by
    hand: a catalog pointing at a Pages node with no kids. Without the check it
    would reach ParsedPdf as pages=() and be filed as needs_ocr, which reads as
    "we could not read this scan" when the truth is there was nothing there.
    """
    no_pages = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n"
        b"trailer\n<< /Root 1 0 R >>\n"
        b"%%EOF\n"
    )
    with pytest.raises(InvalidPdf, match="no pages"):
        parse_pdf(no_pages)


def test_text_is_read_top_to_bottom_not_in_file_order() -> None:
    """sort=True is what keeps a two-column resume from interleaving columns.

    The fixture writes the RIGHT column into the file before the LEFT one, so
    unsorted extraction returns them in storage order. Sorted extraction must
    put the left column's lines ahead of the right column's, because that is
    the order a person reads them in - and the order the LLM will be asked to
    judge as evidence.
    """
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((340, 100), ["RIGHT one", "RIGHT two"])
    page.insert_text((60, 100), ["LEFT one", "LEFT two"])
    data = bytes(document.tobytes())
    document.close()

    # Sorted: the columns are paired per visual line, left before right.
    sorted_text = parse_pdf(data).pages[0]
    assert sorted_text.index("LEFT one") < sorted_text.index("RIGHT one")
    assert sorted_text.index("RIGHT one") < sorted_text.index("LEFT two")

    # And the flag is doing real work: unsorted returns the whole right column
    # before the left one, which would hand the LLM a resume read out of order.
    with pymupdf.open(stream=data, filetype="pdf") as reopened:
        unsorted_text = reopened[0].get_text()
    assert unsorted_text.index("RIGHT one") < unsorted_text.index("LEFT one")


def test_the_same_bytes_always_hash_the_same_and_different_bytes_do_not() -> None:
    """sha256_hex is what makes uq_candidates_job_file a duplicate check.

    Hashing the bytes rather than the file name is the point: one resume sent
    twice under two names is one candidate, and that only holds if the hash
    ignores the name entirely.
    """
    resume = a_real_resume()
    assert sha256_hex(resume) == sha256_hex(resume)
    assert len(sha256_hex(resume)) == 64
    assert sha256_hex(resume) != sha256_hex(resume + b" ")
    # Known value, so a change of algorithm cannot pass silently.
    assert sha256_hex(b"abc").startswith("ba7816bf8f01cfea")
