"""Step 2 of ingestion: one resume of text becomes the pieces we embed.

A chunk is the unit of retrieval AND the unit of citation, so its boundaries
decide two different things at once: whether a search can find a fact, and
whether the recruiter who clicks the answer lands on the page that proves it.
That is why a chunk never spans a page - a citation that says "page 1" has to
mean it - and never spans a section, so a skills list and an interests list can
never embed as one blurred vector.

This module is pure text in, text out. It imports no database and no model, so
every rule below is testable against a string.

Java comparison: a stateless `ChunkingService` whose only collaborator is the
`ParsedPdf` record it is handed.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from app.ingest.pdf import ParsedPdf

# The section headings our resumes actually print, measured rather than
# guessed: `scripts/generate_resumes.py` writes exactly these six, each alone
# on its own line, and all 30 files in `data/resumes` agree.
#
# If you feed this real resumes whose headings differ ("Work History",
# "Technical Skills", "Summary"), ADD THOSE WORDS HERE. Nothing crashes if you
# forget - which is the dangerous part. Every line before the first recognised
# heading counts as the header block, and the header block is not chunked, so a
# resume whose headings are all unknown produces ZERO chunks and silently
# retrieves nothing. The test suite pins this: see
# `test_a_resume_with_no_known_heading_yields_nothing`.
HEADINGS = frozenset(
    {
        "skills",
        "experience",
        "projects",
        "certifications",
        "education",
        "interests",
    }
)

# The name, title, company and email at the top of the page. We deliberately do
# NOT chunk it: it is three lines of contact details that match every query
# about a person weakly and no query about a skill at all, so as a vector it is
# pure noise competing with real evidence. The name still reaches the recruiter
# - it is in `candidates.file_name` and in `resume_text` - it just is not
# something we retrieve ON.
HEADER_SECTION = "header"

# Roughly a third of a page of prose. Big enough that a bullet keeps the
# context of the bullets around it, small enough that one embedding is still
# about one thing. Measured against this corpus: the largest Experience section
# is 243 words, so in practice a section is one chunk and this ceiling is the
# safety net for a longer real resume.
WORDS_PER_CHUNK = 300

# Carried from the end of one chunk into the start of the next, so a fact that
# straddles a boundary is whole in at least one of them. Without it, a chunk
# can split "Chose HNSW over IVFFlat after measuring recall" down the middle
# and neither half retrieves for "HNSW".
OVERLAP_WORDS = 45

# What a bullet looks like once PyMuPDF has extracted it. ReportLab writes
# U+2022; real resumes use any of these. A line starting with one of them is a
# new item, never the continuation of the line above.
BULLET_PREFIXES = ("•", "·", "●", "▪", "‣", "-", "*", "+")


@dataclass(frozen=True)
class Chunk:
    """One piece of a resume, ready to embed. Java comparison: a `record`.

    There is deliberately no `chunk_index` field. The index is the position of
    this chunk in the list `chunk_resume` returns, and `service.py` assigns it
    with `enumerate`, so a stored index cannot disagree with the real order.
    Same reasoning as `ParsedPdf.page_count`: one source of truth per fact.
    """

    # The text we embed and the text a citation shows. Bullets stay one per
    # line, so what the recruiter reads looks like the resume.
    content: str

    # 1-based, matching what `ParsedPdf.pages` means by page 1. This is the
    # number printed next to the evidence, so it has to be the page the words
    # were really on - hence a chunk never crosses a page break.
    page: int

    # The lowercased heading this text sat under: one of HEADINGS. Lowercase on
    # purpose - it matches the section names `profiles.json` uses, so the
    # synthetic labels and the ingested chunks can be compared directly.
    section: str


def heading_of(line: str) -> str | None:
    """The section this line declares, or None if it is ordinary text.

    Exact match, not "a short line must be a heading": the job lines in these
    resumes ("Backend Engineer, Vantage Health") are just as short as the real
    headings, and treating them as sections would scatter one Experience
    section across a chunk per employer. A trailing colon is tolerated because
    "Skills:" is common in hand-written resumes.
    """
    candidate = line.strip().rstrip(":").strip().lower()
    return candidate if candidate in HEADINGS else None


def join_lines(lines: Iterable[str]) -> str:
    """Undo the line breaks a PDF invented, keep the ones that mean something.

    A PDF has no sentences, only lines that fitted the page width, so one
    thought arrives as two lines and must be rejoined. But a bullet list is the
    opposite case: its breaks are real, and flattening them turns six distinct
    achievements into one unreadable paragraph.

    So the rule is: a blank line ends the previous thought, a bullet starts a
    new one, and anything else continues the line above. A word broken across
    lines with a hyphen ("au-" / "tovacuum") is rejoined without the hyphen and
    without a space.

    `lines` is any iterable of strings - the raw lines of one page block.
    """
    joined: list[str] = []

    for raw in lines:
        line = raw.strip()

        # A blank line is a separator, not content. We push an empty marker
        # rather than skipping, so the NEXT line sees "nothing to continue".
        if not line:
            joined.append("")
            continue

        continues_previous = bool(joined) and bool(joined[-1]) and not _is_bullet(line)
        if not continues_previous:
            joined.append(line)
            continue

        previous = joined[-1]
        if previous.endswith("-") and len(previous) > 1 and previous[-2].isalpha():
            # A hyphen at a line end is where the typesetter split a word.
            joined[-1] = previous[:-1] + line
        else:
            joined[-1] = f"{previous} {line}"

    return "\n".join(line for line in joined if line)


def chunk_resume(parsed: ParsedPdf) -> list[Chunk]:
    """Split one parsed resume into the chunks we embed, in reading order.

    Two hard boundaries, both for the same reason - a chunk is a citation:

    * a heading, so a chunk is about one section;
    * a page break, so `Chunk.page` is the page the words were printed on.

    A page break does NOT reset the section. A resume whose Interests list runs
    over onto page 2 continues as `interests` on page 2, because that lone
    bullet is still an interest and labelling it `header` would delete it.

    Returns an empty list for a document with no recognised heading - see the
    note on HEADINGS, that is the failure mode worth knowing about.
    """
    chunks: list[Chunk] = []

    for block in _blocks(parsed):
        if block.section == HEADER_SECTION:
            continue
        text = join_lines(block.lines)
        if not text:
            continue
        chunks.extend(
            Chunk(content=window, page=block.page, section=block.section)
            for window in _windows(text)
        )

    return chunks


@dataclass(frozen=True)
class _Block:
    """A run of lines on ONE page under ONE heading. Internal to this module."""

    page: int
    section: str
    lines: tuple[str, ...]


def _blocks(parsed: ParsedPdf) -> list[_Block]:
    """Cut the document at every heading and every page break.

    `section` deliberately survives the page loop while `page` does not: the
    section is a property of the document, the page is a property of where we
    are in it.
    """
    blocks: list[_Block] = []
    section = HEADER_SECTION
    page = 1
    lines: list[str] = []

    for page_number, page_text in enumerate(parsed.pages, start=1):
        if lines:
            blocks.append(_Block(page=page, section=section, lines=tuple(lines)))
            lines = []
        page = page_number

        for raw in page_text.splitlines():
            heading = heading_of(raw)
            if heading is None:
                lines.append(raw)
                continue
            if lines:
                blocks.append(_Block(page=page, section=section, lines=tuple(lines)))
                lines = []
            # The heading line itself is not kept: it is metadata, now stored
            # in `section`, and embedding the word "Skills" on its own would
            # add a chunk that matches every resume equally.
            section = heading
            page = page_number

    if lines:
        blocks.append(_Block(page=page, section=section, lines=tuple(lines)))

    return blocks


def _windows(text: str) -> list[str]:
    """One block of text as one or more chunks of at most WORDS_PER_CHUNK.

    Packs whole LINES rather than counting words straight through, so a split
    never lands in the middle of a bullet - the chunk a recruiter reads is
    always made of complete items. The overlap is whole lines too: we step back
    from the boundary until at least OVERLAP_WORDS have been carried.
    """
    lines = _split_overlong(text.split("\n"))
    counts = [len(line.split()) for line in lines]

    if sum(counts) <= WORDS_PER_CHUNK:
        return [text]

    windows: list[str] = []
    start = 0
    while start < len(lines):
        end = start
        used = 0
        # `used == 0` lets an over-budget line through alone, which guarantees
        # the loop advances instead of emitting empty chunks forever.
        while end < len(lines) and (used == 0 or used + counts[end] <= WORDS_PER_CHUNK):
            used += counts[end]
            end += 1
        windows.append("\n".join(lines[start:end]))

        if end >= len(lines):
            break

        # Step back over whole lines until enough words are carried forward.
        # `start + 1` is the floor: the next window must begin later than this
        # one did, or we loop.
        back = end
        carried = 0
        while back > start + 1 and carried < OVERLAP_WORDS:
            back -= 1
            carried += counts[back]
        start = back

    return windows


def _split_overlong(lines: list[str]) -> list[str]:
    """Break any single line that is longer than one whole chunk.

    Only a resume written as unbroken paragraphs reaches this. Such a line has
    no internal breaks to pack on, so here - and only here - we cut by word
    count, with the same overlap.
    """
    result: list[str] = []
    step = max(WORDS_PER_CHUNK - OVERLAP_WORDS, 1)

    for line in lines:
        words = line.split()
        if len(words) <= WORDS_PER_CHUNK:
            result.append(line)
            continue
        for begin in range(0, len(words), step):
            piece = words[begin : begin + WORDS_PER_CHUNK]
            if piece:
                result.append(" ".join(piece))
            if begin + WORDS_PER_CHUNK >= len(words):
                break

    return result


def _is_bullet(line: str) -> bool:
    """Does this line start a new item rather than continue the one above?"""
    return line.startswith(BULLET_PREFIXES)
