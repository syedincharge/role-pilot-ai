"""Step 1 of ingestion: is this a PDF we can read, and what does it say?

This module is deliberately the only place that imports PyMuPDF. Everything
downstream works on `ExtractedPdf`, so a different PDF library later is a
change to one file.

Java comparison: a `PdfService` whose checked exceptions have been collapsed
into one `InvalidPdf` the caller can show a user verbatim.
"""

from dataclasses import dataclass

import pymupdf

# Every real PDF starts with these five bytes. We check the CONTENT, not the
# file name: a .docx renamed to .pdf has a name that says PDF and bytes that
# say zip, and the name is the half the uploader controls.
PDF_MAGIC = b"%PDF-"

# A resume is a document, not a scan of a photo album. These bound the damage
# a hostile or mistaken upload can do before we hand bytes to a C library.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PAGES = 20

# Below this many characters across the whole document, there is nothing worth
# embedding and it is almost certainly a scanned image. We keep the candidate
# and mark it `needs_ocr` rather than failing: the recruiter uploaded a real
# resume, we just cannot read it yet. OCR is out of scope.
MIN_TEXT_CHARS = 200


class InvalidPdf(Exception):
    """The upload is not a PDF we can read.

    Every message on this exception is written to be shown to the user as-is,
    so it says what is wrong with their file and never leaks a library detail
    or a path. PyMuPDF raises several types for a broken file; `extract_pdf`
    translates all of them here so callers catch exactly one thing.
    """


@dataclass(frozen=True)
class ExtractedPdf:
    """What we got out of one PDF. Java comparison: a `record`.

    `frozen=True` makes assignment to a field raise, and `pages` is a tuple
    rather than a list, so the whole value is genuinely immutable rather than
    merely looking that way. Chunking reads this and must not be able to
    edit what it was handed.
    """

    page_count: int
    # One entry per page, in order. Index 0 is page 1: chunking turns this
    # into the 1-based `page` a citation shows, so the offset lives in exactly
    # one place (`enumerate(pages, start=1)`).
    pages: tuple[str, ...]
    needs_ocr: bool

    @property
    def text(self) -> str:
        r"""The whole resume, pages separated by a form feed.

        \f rather than \n: it is the character that means "page break", and
        it cannot occur inside extracted page text, so splitting this back
        into pages is lossless. This is what `candidates.resume_text` stores.
        """
        return "\f".join(self.pages)

    @property
    def char_count(self) -> int:
        return sum(len(page) for page in self.pages)


def validate_pdf_bytes(data: bytes) -> None:
    """Reject what we can reject for free, before MuPDF parses anything.

    Cheapest check first, and nothing here allocates: a bad upload costs us a
    length comparison and a five-byte prefix test.
    """
    if not data:
        raise InvalidPdf("The file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        megabytes = MAX_UPLOAD_BYTES // (1024 * 1024)
        raise InvalidPdf(f"The file is larger than {megabytes} MB.")
    if not data.startswith(PDF_MAGIC):
        raise InvalidPdf("The file is not a PDF. Please upload a PDF resume.")


def extract_pdf(data: bytes) -> ExtractedPdf:
    """Validate `data`, then return its text page by page.

    Raises `InvalidPdf` for anything unreadable. A document we can open but
    that holds almost no text comes back with `needs_ocr=True` rather than
    raising, because the file is fine - we are the ones who cannot read it.
    """
    validate_pdf_bytes(data)

    try:
        # A context manager, so the MuPDF document is closed even if a page
        # fails halfway through. `filetype` is passed explicitly because there
        # is no file name to infer it from, and we would not trust one anyway.
        with pymupdf.open(stream=data, filetype="pdf") as document:
            if document.needs_pass:
                raise InvalidPdf("The PDF is password-protected, so its text cannot be read.")
            if document.page_count > MAX_PAGES:
                raise InvalidPdf(
                    f"The PDF has {document.page_count} pages; the limit is {MAX_PAGES}."
                )
            pages = tuple(page.get_text() for page in document)
            page_count = document.page_count
    except InvalidPdf:
        # Ours already, and already worded for the user. Re-raise untouched so
        # the generic translation below cannot overwrite a precise message
        # with a vague one.
        raise
    except (pymupdf.FileDataError, pymupdf.FileNotFoundError, RuntimeError) as exc:
        # Empty, truncated, mis-typed and corrupt files all arrive here:
        # EmptyFileError and FileDataError both derive from RuntimeError, and
        # MuPDF surfaces lower-level failures as plain RuntimeError, so this
        # is one translation point rather than a list we must keep current.
        #
        # `from exc` keeps the original in the traceback, like Java's
        # `new X(msg, cause)`. Without it the real cause is lost and a bug
        # report says only "could not be read".
        raise InvalidPdf("The PDF could not be read; it may be corrupt.") from exc

    return ExtractedPdf(
        page_count=page_count,
        pages=pages,
        # Judged on the whole document, not per page: a resume whose first page
        # is a graphic cover still has readable text on page 2.
        needs_ocr=sum(len(page) for page in pages) < MIN_TEXT_CHARS,
    )
