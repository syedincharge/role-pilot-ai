"""Step 1 of ingestion: is this a PDF we can read, and what does it say?

This module is deliberately the only place that imports PyMuPDF. Everything
downstream takes a `ParsedPdf`, so swapping the PDF library later is a change
to one file.

Java comparison: a `PdfService` whose several checked exceptions have been
collapsed into one `InvalidPdf` the caller can show a user verbatim.
"""

import hashlib
from dataclasses import dataclass

import pymupdf

# Every real PDF starts with these five bytes. We check the CONTENT, not the
# file name: a .docx renamed to .pdf has a name that says PDF and bytes that
# say zip, and the name is the half the uploader controls.
PDF_MAGIC = b"%PDF-"

# A resume is a document, not a scan of a photo album. These bound the damage
# a hostile or mistaken upload can do before its bytes reach a C library.
MAX_BYTES = 10 * 1024 * 1024
MAX_PAGES = 20

# Below this many characters across the whole document there is nothing worth
# embedding, and it is almost certainly a scan. We keep the candidate and mark
# it `needs_ocr` rather than failing: the recruiter uploaded a real resume, we
# are simply unable to read it. OCR is out of scope.
MIN_TEXT_CHARS = 200


class InvalidPdf(Exception):
    """The upload is not a PDF we can read.

    Every message raised on this exception is written to be shown to the user
    as-is, so it says what is wrong with their file and never leaks a library
    detail or a path. PyMuPDF raises several types for a broken file;
    `parse_pdf` translates all of them here so callers catch exactly one thing.
    """


def sha256_hex(data: bytes) -> str:
    """A 64-character fingerprint of the exact bytes uploaded.

    The same file always hashes the same, which is what makes
    `uq_candidates_job_file` a duplicate check rather than a guess. Hashing the
    BYTES and not the file name matters: the same resume sent twice under two
    names is one candidate, and two different resumes sharing a name are two.
    """
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class ParsedPdf:
    """The text of one PDF. Java comparison: a `record`.

    ONE field. `page_count`, `char_count` and `needs_ocr` are all derived from
    `pages`, so they are properties rather than stored values: a stored
    page_count can disagree with len(pages), and a derived one cannot. That
    matters here because `page_count` is written to the database while `pages`
    decides the citation page, so drift between them would mislabel evidence.

    `frozen=True` makes assignment raise, and `pages` is a tuple rather than a
    list, so the value is genuinely immutable rather than merely looking that
    way. Chunking reads this and must not be able to edit what it was handed.

    Careful with properties on a dataclass: declaring `page_count: int` as a
    field AND defining a property of the same name makes the property object
    that field's default, which breaks class creation with a message naming
    neither. A derived value gets a property and no annotation.
    """

    # One entry per page, in order. Index 0 is page 1: chunking turns this into
    # the 1-based `page` a citation shows, so the offset lives in exactly one
    # place (`enumerate(pages, start=1)`).
    pages: tuple[str, ...]

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def text(self) -> str:
        r"""The whole resume, pages separated by a form feed.

        \f rather than \n: it is the character that means "page break", and it
        cannot occur inside extracted page text, so splitting this back into
        pages is lossless. This is what `candidates.resume_text` stores.
        """
        return "\f".join(self.pages)

    @property
    def char_count(self) -> int:
        """Characters of real text, ignoring whitespace a PDF emits for layout.

        Stripped per page on purpose: a scanned page is rarely empty - it
        carries spaces and newlines from its image boxes - so counting raw
        length would let a scan clear MIN_TEXT_CHARS on whitespace alone.
        """
        return sum(len(page.strip()) for page in self.pages)

    @property
    def needs_ocr(self) -> bool:
        """Almost no text means a scan: keep the candidate, skip embedding.

        Judged on the whole document rather than per page, so a graphic cover
        page followed by readable text is not mistaken for an image.
        """
        return self.char_count < MIN_TEXT_CHARS


def validate_pdf_bytes(data: bytes) -> None:
    """Reject what we can reject for free, before MuPDF parses anything.

    Cheapest first, and nothing here allocates: a bad upload costs us a length
    comparison and a five-byte prefix test.
    """
    if not data:
        raise InvalidPdf("The file is empty.")
    if len(data) > MAX_BYTES:
        raise InvalidPdf(f"The file is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    if not data.startswith(PDF_MAGIC):
        raise InvalidPdf("The file is not a PDF. Please upload a PDF resume.")


def parse_pdf(data: bytes) -> ParsedPdf:
    """Validate `data`, then return its text page by page.

    Raises `InvalidPdf` for anything unreadable. A document we can open but
    that holds almost no text comes back with `needs_ocr=True` rather than
    raising, because that file is fine - we are the ones who cannot read it.
    """
    validate_pdf_bytes(data)

    try:
        # A context manager, so the MuPDF document is closed even if a page
        # fails halfway through - the equivalent of try-with-resources.
        # `filetype` is passed explicitly because there is no file name to
        # infer it from, and we would not trust one anyway.
        with pymupdf.open(stream=data, filetype="pdf") as document:
            if document.needs_pass:
                raise InvalidPdf("The PDF is password-protected, so its text cannot be read.")
            if document.page_count == 0:
                raise InvalidPdf("The PDF has no pages.")
            if document.page_count > MAX_PAGES:
                raise InvalidPdf(
                    f"The PDF has {document.page_count} pages; the limit is {MAX_PAGES}."
                )
            # sort=True reads blocks top to bottom instead of in the order the
            # file happens to store them, which is what keeps a two-column
            # resume from interleaving its columns into nonsense. On our
            # single-column corpus it also inserts a blank line between
            # blocks, which gives chunking a cleaner section boundary.
            pages = tuple(page.get_text(sort=True) for page in document)
    except InvalidPdf:
        # Ours already, and already worded for the user. The broad clause below
        # would otherwise catch these on the way out and replace a precise
        # message with a vague one. This re-raise is what makes catching
        # `Exception` safe here rather than careless.
        raise
    except Exception as exc:
        # Empty, truncated, mis-typed and corrupt files all arrive here. The
        # catch is deliberately broad because MuPDF reports damage through
        # several types (EmptyFileError, FileDataError, and plain RuntimeError
        # out of the C layer) and the answer is the same for every one: we
        # cannot read this file. Nothing is guessed from the exception type, so
        # the Part 6 warning about broad excepts does not apply here - this
        # narrows by LOCATION, wrapping only the parse rather than a pipeline.
        #
        # `from exc` keeps the original on __cause__, the equivalent of
        # `new X(msg, cause)`. Without it a bug report says only "could not be
        # read" and the real reason is gone.
        raise InvalidPdf("The PDF could not be read; it may be corrupt.") from exc

    return ParsedPdf(pages=pages)
