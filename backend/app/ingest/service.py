"""Step 6 of ingestion: the seven steps, in order, inside one transaction.

Every module under `app/ingest/` so far is a pure function over text. This one
is the opposite and it is the only one of its kind: it owns the database, the
file system and the order of operations. Keeping that in a single place is what
lets the other five be tested with no Postgres and no key.

The seven steps, which is what `ingest_pdf` reads as top to bottom:

    1. parse and validate the PDF            (pdf.parse_pdf)
    2. hash the bytes, refuse a duplicate    (SELECT, then the UNIQUE index)
    3. save the file under uploads/
    4. create the candidate row as `pending`
    5. stop at `needs_ocr` if there is no text to read
    6. chunk, redact, tag, embed             (the paid call)
    7. write the chunks and commit as `indexed`

Two things in here were bugs first and are now the design.

DUPLICATES ARE GUARDED TWICE. The SELECT in step 2 exists for the friendly
answer: the recruiter sent the same file again and gets told so. It cannot
catch two uploads of the same file arriving at the same moment, because both
SELECTs run before either INSERT. `uq_candidates_job_file` catches that one, as
an IntegrityError at flush().

AN IntegrityError IS NOT PROOF OF A DUPLICATE. The first version of this file
treated every IntegrityError as one, and running the loader with a job id that
did not exist printed "duplicate" thirty times - it was a FOREIGN KEY
violation, reported as the thing we happened to be expecting. The fix is in
`_duplicate_of`: after the error, go and LOOK for the row that would have won
the race, and re-raise if there is none. Catching a broad exception and
guessing its meaning turns a real bug into a shrug.

Java comparison: an @Transactional service method - except that the
transaction is the session the caller passes in, so a test can hand over one
it never commits.
"""

from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.ingest.chunking import chunk_resume
from app.ingest.embeddings import Embedder, EmbeddingError
from app.ingest.pdf import ParsedPdf, parse_pdf, sha256_hex
from app.ingest.redact import find_email, find_name, looks_like_name, redact
from app.ingest.skills import extract_skills
from app.models import Candidate, ResumeChunk

# The four values `candidates.ingest_status` may hold, which is enforced by
# `ck_candidates_ingest_status`. Written out here because the CHECK rejects a
# typo at COMMIT time, far from the line that made it.
STATUS_PENDING = "pending"
STATUS_INDEXED = "indexed"
STATUS_NEEDS_OCR = "needs_ocr"
STATUS_FAILED = "failed"

# Not a row status: no candidate is ever stored as "duplicate". It is what
# `IngestResult` reports when nothing was created because the row already
# existed, and the id it carries is the EXISTING candidate's.
RESULT_DUPLICATE = "duplicate"

# Column widths from `models.Candidate`. Truncating here gives a stored value;
# not truncating gives a `StringDataRightTruncation` from Postgres at commit,
# naming a column and nothing about the resume that caused it.
MAX_NAME = 200
MAX_EMAIL = 320
MAX_FILE_NAME = 255


@dataclass(frozen=True)
class IngestResult:
    """What happened, in a shape the API layer can return as-is.

    `status` is the row's `ingest_status`, except for RESULT_DUPLICATE. Every
    outcome here is a SUCCESSFUL call: a resume we cannot read and a failed
    embedding both leave a row the recruiter can see and retry. Only an
    unreadable file raises, because then there is nothing to show.
    """

    candidate_id: int
    status: str
    chunk_count: int
    message: str

    @property
    def is_duplicate(self) -> bool:
        return self.status == RESULT_DUPLICATE


async def ingest_pdf(
    session: AsyncSession,
    *,
    job_id: int,
    file_name: str,
    data: bytes,
    embedder: Embedder,
) -> IngestResult:
    """Run the seven steps for one uploaded PDF.

    Raises `InvalidPdf` (from step 1) when the upload is not a readable PDF.
    That is the one case with nothing to store, so it is the one case that
    raises; its message is already written for the user.

    `embedder` is a parameter rather than something this function builds, which
    is what lets the service tests run with `FakeEmbedder` and no key. Java
    comparison: constructor injection, minus the constructor.
    """
    # --- 1. parse and validate -------------------------------------------
    parsed = parse_pdf(data)

    # --- 2. hash and refuse a duplicate ----------------------------------
    file_hash = sha256_hex(data)
    existing = await _duplicate_of(session, job_id=job_id, file_hash=file_hash)
    if existing is not None:
        return IngestResult(
            candidate_id=existing.id,
            status=RESULT_DUPLICATE,
            chunk_count=0,
            message=f"This file was already uploaded for this job as {existing.file_name!r}.",
        )

    # --- 3. decide where the file goes -----------------------------------
    # Named by hash, not by the uploaded name: two recruiters' "resume.pdf"
    # cannot collide, and a name like "../../etc/passwd" cannot escape the
    # directory because the name is never used as a path component.
    #
    # The path is decided here and the BYTES are written after step 4, once the
    # row exists. Writing first is what the step list suggests and it leaves
    # litter: a rejected insert - the duplicate race, or a job_id that does not
    # exist - had already created a file nothing in the database points at.
    # Measured, not theorised: an early run of this left `uploads/10000000/`
    # behind from a bad job id.
    relative_path = Path("uploads") / str(job_id) / f"{file_hash}.pdf"

    # --- 4. create the candidate as `pending` ----------------------------
    candidate = Candidate(
        job_id=job_id,
        full_name=_candidate_name(parsed, file_name),
        email=_candidate_email(parsed),
        # UNREDACTED on purpose. This is the copy a recruiter reads and the
        # copy `reingest` re-chunks; redaction protects the EMBEDDING, not the
        # human. The redacted text is what goes into `resume_chunks.content`.
        resume_text=parsed.text,
        file_name=file_name[:MAX_FILE_NAME],
        file_hash=file_hash,
        file_path=relative_path.as_posix(),
        page_count=parsed.page_count,
        ingest_status=STATUS_PENDING,
    )
    session.add(candidate)
    try:
        # flush(), not commit(): this sends the INSERT and assigns the id while
        # leaving the transaction open, so the UNIQUE violation surfaces HERE,
        # where it can still be told apart from a foreign-key error.
        await session.flush()
    except IntegrityError:
        # The session is unusable after a failed flush, so the rollback is not
        # optional - it is what makes the SELECT below possible at all.
        await session.rollback()
        winner = await _duplicate_of(session, job_id=job_id, file_hash=file_hash)
        if winner is None:
            # No winning row means this was NOT the duplicate race. It is a bad
            # job_id, a CHECK violation, or a bug - and every one of those must
            # reach the caller instead of being reported as "duplicate".
            raise
        return IngestResult(
            candidate_id=winner.id,
            status=RESULT_DUPLICATE,
            chunk_count=0,
            message="This file was uploaded for this job at the same moment by another request.",
        )

    # The row is real, so the file can be written. The other ordering risk is
    # this one: a row pointing at a file that was never written. It is reported
    # rather than raised, because the resume IS in `resume_text` and only the
    # retry button - which re-reads the file - is lost.
    try:
        _write_upload(relative_path, data)
    except OSError as exc:
        return await _finish(
            session,
            candidate,
            status=STATUS_FAILED,
            chunk_count=0,
            message="The resume could not be saved to disk. Please upload it again.",
            error=f"{type(exc).__name__}: {exc}",
        )

    # --- 5. nothing to read ----------------------------------------------
    if parsed.needs_ocr:
        # A real resume we cannot read, so the candidate is KEPT and the status
        # says why. No chunks, no embedding call, no charge.
        return await _finish(
            session,
            candidate,
            status=STATUS_NEEDS_OCR,
            chunk_count=0,
            message=(
                f"{candidate.page_count} page(s) held almost no text, so this looks like a "
                "scan. The file is stored, but it cannot be searched without OCR."
            ),
        )

    # --- 6. chunk, redact, tag, embed ------------------------------------
    return await _index(session, candidate, parsed, embedder)


async def reingest(
    session: AsyncSession,
    *,
    candidate_id: int,
    embedder: Embedder,
) -> IngestResult:
    """Run steps 5-7 again from the stored file. The retry button.

    This is why the upload is kept on disk. A `failed` candidate is almost
    always a transient embedding failure - a rate limit, a timeout, a provider
    having a bad afternoon - and the recruiter should not have to find and
    re-upload the PDF to get past it.

    Re-chunks from the FILE rather than from `resume_text`, so a fix to
    chunking or to the heading vocabulary takes effect too. Existing chunks are
    deleted first: without that, `uq_resume_chunks_candidate_index` would
    reject a second chunk 0, which is the constraint doing its job.
    """
    candidate = await session.get(Candidate, candidate_id)
    if candidate is None:
        raise LookupError(f"No candidate with id {candidate_id}.")

    path = _uploads_root().parent / candidate.file_path
    try:
        data = path.read_bytes()
    except OSError as exc:
        return await _finish(
            session,
            candidate,
            status=STATUS_FAILED,
            chunk_count=0,
            message="The stored file could not be read, so this resume must be uploaded again.",
            error=f"{type(exc).__name__}: {exc}",
        )

    parsed = parse_pdf(data)
    candidate.resume_text = parsed.text
    candidate.page_count = parsed.page_count

    # DELETE in one statement rather than loading the chunks to delete them:
    # there is nothing to inspect, and a resume can hold a few hundred.
    await session.execute(delete(ResumeChunk).where(ResumeChunk.candidate_id == candidate.id))

    if parsed.needs_ocr:
        return await _finish(
            session,
            candidate,
            status=STATUS_NEEDS_OCR,
            chunk_count=0,
            message="The stored file still holds almost no text; it needs OCR.",
        )
    return await _index(session, candidate, parsed, embedder)


async def _index(
    session: AsyncSession,
    candidate: Candidate,
    parsed: ParsedPdf,
    embedder: Embedder,
) -> IngestResult:
    """Steps 6 and 7: the paid call, then the rows.

    Split out of `ingest_pdf` because `reingest` needs exactly this and nothing
    else, and a copy of it would be a copy that drifts.
    """
    chunks = chunk_resume(parsed)
    if not chunks:
        # The PDF has text but no section this pipeline recognises, so there is
        # nothing to embed and nothing searchable. `failed` rather than
        # `needs_ocr`, because OCR is not the fix - the heading vocabulary in
        # `chunking.HEADINGS` is - and `reingest` will pick it up once that
        # vocabulary learns the heading this resume used.
        return await _finish(
            session,
            candidate,
            status=STATUS_FAILED,
            chunk_count=0,
            message=(
                "No section of this resume could be recognised, so none of it could be "
                "indexed. Its headings may be unusual."
            ),
            error="chunking produced no chunks",
        )

    # Redact BEFORE embedding, which is the whole point of the fairness
    # guardrail, and store the redacted text as the chunk's content: a chunk is
    # what the LLM is shown as evidence, so the name must not be in it either.
    # The unredacted resume stays in `candidates.resume_text`.
    name = _name_to_redact(candidate, parsed)
    contents = [redact(chunk.content, full_name=name) for chunk in chunks]

    try:
        vectors = await embedder.embed(contents)
    except EmbeddingError as exc:
        # Committed as `failed`, WITH the message. The transaction so far
        # (candidate row, deleted chunks) is kept on purpose: a row the
        # recruiter can see and retry beats an upload that vanished, and
        # `reingest` has everything it needs to try again.
        return await _finish(
            session,
            candidate,
            status=STATUS_FAILED,
            chunk_count=0,
            message="The resume was stored but could not be indexed. Try again.",
            error=str(exc),
        )

    if len(vectors) != len(contents):
        # Belt and braces over `embeddings._vectors_from`, which already checks
        # this per batch. Zipping a short list would silently drop chunks.
        return await _finish(
            session,
            candidate,
            status=STATUS_FAILED,
            chunk_count=0,
            message="The resume was stored but could not be indexed. Try again.",
            error=f"expected {len(contents)} vectors, received {len(vectors)}",
        )

    # --- 7. write the chunks ---------------------------------------------
    # strict=True because the three lists MUST be the same length: a silent
    # truncation here is a chunk stored against another chunk's vector.
    rows = zip(chunks, contents, vectors, strict=True)
    session.add_all(
        [
            ResumeChunk(
                candidate_id=candidate.id,
                # The POSITION is the index. Nothing upstream assigns one:
                # `Chunk` has no chunk_index precisely so that this single
                # `enumerate` is the only place the ordering is decided.
                chunk_index=index,
                page=chunk.page,
                section=chunk.section,
                content=content,
                embedding=vector,
                skills=extract_skills(content),
            )
            for index, (chunk, content, vector) in enumerate(rows)
        ]
    )
    return await _finish(
        session,
        candidate,
        status=STATUS_INDEXED,
        chunk_count=len(chunks),
        message=f"Indexed {len(chunks)} chunk(s) across {candidate.page_count} page(s).",
    )


async def _finish(
    session: AsyncSession,
    candidate: Candidate,
    *,
    status: str,
    chunk_count: int,
    message: str,
    error: str | None = None,
) -> IngestResult:
    """Set the final status, commit, and report it.

    One exit for every outcome, so no path can commit a row still saying
    `pending`. `ingest_error` is cleared when the status is not a failure:
    a successful `reingest` must not leave last time's error on the row.
    """
    candidate.ingest_status = status
    candidate.ingest_error = error
    await session.commit()
    return IngestResult(
        candidate_id=candidate.id,
        status=status,
        chunk_count=chunk_count,
        message=message,
    )


async def _duplicate_of(session: AsyncSession, *, job_id: int, file_hash: str) -> Candidate | None:
    """The candidate that already holds these bytes for this job, if any.

    Called twice: once before the INSERT for the friendly answer, and once
    AFTER an IntegrityError to find out whether a duplicate is really what
    happened. The second call is the fix for the bug described at the top of
    this file.
    """
    result = await session.execute(
        select(Candidate).where(
            Candidate.job_id == job_id,
            Candidate.file_hash == file_hash,
        )
    )
    return result.scalars().first()


def _uploads_root() -> Path:
    return get_settings().uploads_dir


def _write_upload(relative_path: Path, data: bytes) -> None:
    """Save the bytes under uploads/, creating the job's folder if needed.

    `relative_path` already starts with "uploads/", so it is resolved against
    the PARENT of the uploads directory - that keeps one string in
    `file_path` that reads the same in the database and on disk.
    """
    destination = _uploads_root().parent / relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)


def _candidate_name(parsed: ParsedPdf, file_name: str) -> str:
    """The name for `candidates.full_name`, which is NOT NULL.

    `find_name` returns None whenever the first line is not name-shaped, and
    the column still needs a value, so the file name is the fallback:
    "tony-knuth.pdf" becomes "Tony Knuth". A recruiter uploading
    "resume-final-v2.pdf" gets "Resume Final V2", which is wrong but visible
    and editable - and much better than refusing the upload over a file name.
    """
    found = find_name(parsed.text)
    if found:
        return found[:MAX_NAME]
    return (_name_from_file_name(file_name) or file_name)[:MAX_NAME]


def _name_from_file_name(file_name: str) -> str:
    """ "05-tony-knuth.pdf" -> "Tony Knuth"."""
    stem = Path(file_name).stem
    words = [word for word in stem.replace("_", " ").replace("-", " ").split() if word]
    # A leading counter from the generated corpus is not part of the name.
    if words and words[0].isdigit():
        words = words[1:]
    return " ".join(word.capitalize() for word in words)


def _candidate_email(parsed: ParsedPdf) -> str | None:
    email = find_email(parsed.text)
    if email is None or len(email) > MAX_EMAIL:
        # Over the column width it is not an address, it is a parse accident.
        return None
    return email


def _name_to_redact(candidate: Candidate, parsed: ParsedPdf) -> str:
    """Which string `redact` should erase - and "" when there is no safe answer.

    `candidate.full_name` may have come from the FILE NAME, and that fallback
    is not always a person: redacting "Resume Final V2" would delete the word
    "resume" from every chunk of the document. So the stored name is used only
    when it is name-shaped, and the empty string - the explicit "keep the
    name" in `redact` - is passed when it is not.

    Passing None instead would be wrong here: that means "work it out from the
    text", and `find_name` run on a MID-RESUME chunk reads whatever line
    happens to be first. This decision belongs to the service, which has the
    whole document, not to a per-chunk call that has one paragraph.
    """
    found = find_name(parsed.text)
    if found:
        return found
    return candidate.full_name if looks_like_name(candidate.full_name) else ""
