"""Chunking, tested against strings and against all 30 real resumes.

No database and no network here: chunking is pure text in, text out, so every
rule can be checked on a `ParsedPdf` built in memory. The corpus tests at the
bottom are the ones that would catch a change in `generate_resumes.py` that
quietly renames a heading.
"""

from pathlib import Path

import pytest

from app.ingest.chunking import (
    HEADINGS,
    OVERLAP_WORDS,
    WORDS_PER_CHUNK,
    Chunk,
    chunk_resume,
    heading_of,
    join_lines,
)
from app.ingest.pdf import ParsedPdf, parse_pdf

RESUME_DIR = Path(__file__).resolve().parent.parent / "data" / "resumes"


def a_resume(*pages: str) -> ParsedPdf:
    """A ParsedPdf from page text written inline, so a test reads as a fixture."""
    return ParsedPdf(pages=tuple(pages))


def real_resumes() -> list[Path]:
    return sorted(RESUME_DIR.glob("*.pdf"))


# --- heading detection ------------------------------------------------------


def test_a_known_heading_is_recognised_whatever_its_case():
    assert heading_of("Skills") == "skills"
    assert heading_of("EXPERIENCE") == "experience"
    assert heading_of("  education  ") == "education"


def test_a_heading_may_carry_a_trailing_colon():
    assert heading_of("Skills:") == "skills"


def test_a_job_line_is_not_mistaken_for_a_heading():
    """The trap a "short line means heading" rule would fall into.

    These lines are as short as the real headings. If they counted as
    sections, one Experience section would scatter into a chunk per employer
    and every chunk would carry a section name no query uses.
    """
    assert heading_of("Backend Engineer, Vantage Health") is None
    assert heading_of("Oct 2023 - Present") is None
    assert heading_of("Skills and Tools") is None


# --- join_lines ------------------------------------------------------------


def test_a_sentence_broken_across_lines_is_rejoined():
    text = join_lines(["Ran incident response for a", "four-hour outage."])
    assert text == "Ran incident response for a four-hour outage."


def test_a_word_broken_with_a_hyphen_is_rejoined_without_it():
    assert join_lines(["Tuned Postgres au", "tovacuum"]) == "Tuned Postgres au tovacuum"
    assert join_lines(["Tuned Postgres au-", "tovacuum"]) == "Tuned Postgres autovacuum"


def test_every_bullet_keeps_its_own_line():
    lines = ["• Shipped a REST API", "• Ran incident response", "• Tuned Postgres"]
    assert join_lines(lines).splitlines() == lines


def test_a_bullet_that_wraps_is_rejoined_but_the_next_bullet_is_not():
    text = join_lines(
        [
            "• Designed and shipped a public REST API",
            "used by 300 external customers",
            "• Ran incident response for an outage",
        ]
    )
    assert text.splitlines() == [
        "• Designed and shipped a public REST API used by 300 external customers",
        "• Ran incident response for an outage",
    ]


def test_a_blank_line_ends_a_thought():
    text = join_lines(["Education", "", "BEng Software Engineering, 2013"])
    assert text.splitlines() == ["Education", "BEng Software Engineering, 2013"]


def test_blank_lines_never_survive_into_the_text():
    assert join_lines(["", "", "one", "", ""]) == "one"
    assert join_lines(["", " ", ""]) == ""


@pytest.mark.parametrize("prefix", ["•", "-", "*", "+", "·"])
def test_each_bullet_character_starts_a_new_line(prefix):
    text = join_lines(["First item", f"{prefix} Second item"])
    assert len(text.splitlines()) == 2


# --- sections and pages ----------------------------------------------------


def test_the_header_block_is_not_chunked():
    """Name, title and email are findable, not retrievable - see HEADER_SECTION."""
    chunks = chunk_resume(
        a_resume("Tony Knuth\nBackend Engineer · tony@example.com\n\nSkills\n\nJava, SQL\n")
    )
    assert [c.section for c in chunks] == ["skills"]
    assert "tony@example.com" not in chunks[0].content


def test_a_resume_with_no_known_heading_yields_nothing():
    """The quiet failure HEADINGS warns about, pinned so it cannot surprise us.

    Every line sits in the header block, the header block is not chunked, and
    nothing raises. A resume headed "Work History" instead of "Experience"
    indexes as zero chunks unless that word is added to HEADINGS.
    """
    assert chunk_resume(a_resume("Tony Knuth\n\nWork History\n\n• Shipped an API\n")) == []


def test_each_section_becomes_its_own_chunk():
    chunks = chunk_resume(
        a_resume(
            "Tony Knuth\n\nSkills\n\nJava, SQL\n\nExperience\n\n"
            "• Shipped an API\n\nEducation\n\nBEng, 2013\n"
        )
    )
    assert [c.section for c in chunks] == ["skills", "experience", "education"]
    assert [c.page for c in chunks] == [1, 1, 1]


def test_the_heading_word_itself_is_not_embedded():
    (chunk,) = chunk_resume(a_resume("Tony\n\nSkills\n\nJava, SQL\n"))
    assert chunk.content == "Java, SQL"


def test_a_chunk_never_spans_a_page_break():
    """The citation rule. `page` has to be the page the words were printed on."""
    chunks = chunk_resume(
        a_resume("Tony\n\nExperience\n\n• Shipped an API\n", "• Ran an incident\n")
    )
    assert [(c.page, c.content) for c in chunks] == [
        (1, "• Shipped an API"),
        (2, "• Ran an incident"),
    ]


def test_a_section_that_runs_over_a_page_keeps_its_section_on_the_next_page():
    """Measured from the corpus: 22-yukihiro-rossum.pdf ends page 1 mid-Interests.

    A page break starts a new chunk but is not a new section. Resetting the
    section here would label that trailing bullet `header` and drop it.
    """
    chunks = chunk_resume(a_resume("Tony\n\nInterests\n\n• Plays chess\n", "• Enjoys cooking\n"))
    assert [c.section for c in chunks] == ["interests", "interests"]
    assert chunks[1].page == 2


def test_a_heading_at_the_top_of_a_later_page_starts_that_section_there():
    chunks = chunk_resume(a_resume("Tony\n\nSkills\n\nJava\n", "Interests\n\n• Chess\n"))
    assert [(c.section, c.page) for c in chunks] == [("skills", 1), ("interests", 2)]


def test_an_empty_section_produces_no_chunk():
    chunks = chunk_resume(a_resume("Tony\n\nSkills\n\n\n\nExperience\n\n• Shipped an API\n"))
    assert [c.section for c in chunks] == ["experience"]


def test_an_empty_document_produces_no_chunks():
    assert chunk_resume(a_resume()) == []
    assert chunk_resume(a_resume("", "")) == []


def test_a_chunk_is_immutable():
    chunk = Chunk(content="Java", page=1, section="skills")
    with pytest.raises(AttributeError):
        chunk.page = 2  # type: ignore[misc]


def test_chunk_index_is_the_list_position():
    """There is no chunk_index field; the order of the list IS the order."""
    chunks = chunk_resume(
        a_resume("Tony\n\nSkills\n\nJava\n\nExperience\n\n• One\n\nEducation\n\nBEng\n")
    )
    assert [c.content for c in chunks] == ["Java", "• One", "BEng"]


# --- windowing -------------------------------------------------------------


def long_section(bullets: int, words_each: int = 10) -> ParsedPdf:
    lines = [f"• {' '.join(f'word{i}x{n}' for n in range(words_each))}" for i in range(bullets)]
    return a_resume("Tony\n\nExperience\n\n" + "\n".join(lines) + "\n")


def test_a_section_under_the_limit_is_one_chunk():
    chunks = chunk_resume(long_section(bullets=5))
    assert len(chunks) == 1


def test_a_section_over_the_limit_is_split():
    """Never exercised by this corpus - its largest section is 243 words - so
    the window path is tested on a fixture built to be too long."""
    chunks = chunk_resume(long_section(bullets=60))  # ~660 words
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.content.split()) <= WORDS_PER_CHUNK


def test_consecutive_chunks_overlap():
    chunks = chunk_resume(long_section(bullets=60))
    first, second = chunks[0], chunks[1]
    shared = set(first.content.splitlines()) & set(second.content.splitlines())
    assert shared, "no overlap: a fact on the boundary would be split in both"
    assert sum(len(line.split()) for line in shared) >= OVERLAP_WORDS


def test_a_split_never_lands_inside_a_bullet():
    for chunk in chunk_resume(long_section(bullets=60)):
        for line in chunk.content.splitlines():
            assert line.startswith("• ")


def test_every_bullet_survives_the_split():
    parsed = long_section(bullets=60)
    expected = {line for line in parsed.pages[0].splitlines() if line.startswith("•")}
    seen = {line for c in chunk_resume(parsed) for line in c.content.splitlines()}
    assert seen == expected


def test_a_single_overlong_line_is_cut_by_words():
    """A resume written as paragraphs has no line breaks to pack on."""
    paragraph = " ".join(f"word{n}" for n in range(800))
    chunks = chunk_resume(a_resume(f"Tony\n\nExperience\n\n{paragraph}\n"))
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.content.split()) <= WORDS_PER_CHUNK


# --- the real corpus -------------------------------------------------------


def test_every_real_resume_produces_chunks():
    assert len(real_resumes()) == 30
    for path in real_resumes():
        chunks = chunk_resume(parse_pdf(path.read_bytes()))
        assert chunks, f"{path.name} produced no chunks"


def test_every_real_chunk_is_valid_for_the_database():
    """What `resume_chunks` requires: non-empty content, a real page, a section."""
    for path in real_resumes():
        parsed = parse_pdf(path.read_bytes())
        for chunk in chunk_resume(parsed):
            assert chunk.content.strip()
            assert 1 <= chunk.page <= parsed.page_count
            assert chunk.section in HEADINGS
            assert len(chunk.section) <= 50  # resume_chunks.section is String(50)


def test_every_real_resume_has_its_skills_and_experience_indexed():
    """The two sections every query in the eval set depends on."""
    for path in real_resumes():
        sections = {c.section for c in chunk_resume(parse_pdf(path.read_bytes()))}
        assert {"skills", "experience", "education"} <= sections, path.name


def test_no_real_chunk_contains_a_contact_email():
    """The header block really is excluded, across the whole corpus."""
    for path in real_resumes():
        for chunk in chunk_resume(parse_pdf(path.read_bytes())):
            assert "@example.com" not in chunk.content, path.name


def test_the_page_of_a_real_chunk_matches_the_page_its_text_is_on():
    """Compared word by word, not as a substring.

    `join_lines` merges a job line with its dates line on purpose, so a
    chunk's first line is not a literal slice of the page. Its WORDS still all
    have to come from the page the chunk claims, which is what a citation
    promises.
    """
    for path in real_resumes():
        parsed = parse_pdf(path.read_bytes())
        for chunk in chunk_resume(parsed):
            on_page = set(parsed.pages[chunk.page - 1].split())
            strays = [word for word in chunk.content.split() if word not in on_page]
            assert not strays, f"{path.name}: {strays} not on page {chunk.page}"
