"""Tests for the synthetic resume fixture: do the PDFs say what the labels claim?

These are the tests that make the eval trustworthy. `eval/bullets.py` and
`scripts/generate_resumes.py` both validate themselves at run time, but they
only ever check their own data structures. These tests check the one thing the
generator cannot: that the words really reached the page. The PDFs are what
Part 4's ingestion pipeline will actually read, and a line that the labels
promise but no extractor can find is a false failure - a recall score that
blames retrieval for a bug in the printer.

So nothing here trusts `profiles.json` about the document. Every assertion
about what a resume contains is made against text pulled back out of the PDF
with PyMuPDF, the same library the ingestion pipeline uses.

No database, so these run without docker-compose up.
"""

from __future__ import annotations

import json
import re

# `import pymupdf` is the modern name for the library that used to be imported
# as `fitz`; `fitz.open` and `pymupdf.open` are the same function, and the old
# alias now emits a deprecation warning.
import pymupdf
import pytest

from eval.bullets import INTERESTS, POSITIVE, QUESTIONS, WORK_FILLER
from scripts.generate_resumes import (
    GENERATED_PDFS,
    LABELS_JSON,
    MIN_NEGATIVES,
    MIN_POSITIVES,
    N_CANDIDATES,
    PROFILES_JSON,
    RESUME_DIR,
)
from scripts.generate_resumes import main as regenerate

# The phrase that makes each question the question it is, written out here
# rather than imported from `eval.bullets`.
#
# Deliberately a second, independent statement of the same intent. The library
# already enforces the one-question rule against SKILL_FOR_QUESTION, so
# importing that list would re-run the library's check with the library's own
# data and pass by construction. These phrases were written from the ten
# question texts instead, so they can catch an overlap the skill tag misses:
# "Carried the support rotation at the weekend" names no skill in
# SKILL_FOR_QUESTION, and is still unmistakably Q05's on-call work.
KEY_PHRASES: dict[str, tuple[str, ...]] = {
    "Q01": ("ci/cd", "pipeline", "github actions", "continuous delivery", "deploy"),
    "Q02": ("kafka", "consumer", "event stream", "broker"),
    "Q03": ("aws", "lambda", "s3", "cloud", "deploy"),
    "Q04": ("postgres", "autovacuum", "query latency", "index", "database"),
    "Q05": ("on-call", "on call", "pager", "rotation", "incident", "outage", "postmortem"),
    "Q06": ("public api", "rest", "endpoint"),
    "Q07": ("mentor", "junior engineer", "onboarding", "graduate hire"),
    "Q08": ("terraform", "infrastructure as code"),
    "Q09": (
        "pgvector",
        "vector search",
        "semantic search",
        "embedding",
        "hnsw",
        "ivfflat",
        "nearest neighbour",
    ),
    "Q10": ("kubernetes", "k8s", "pod", "cluster"),
}


# --- helpers ---------------------------------------------------------------


def _squash(text: str) -> str:
    """Collapse every run of whitespace to one space.

    PDFs have no sentences, only positioned glyphs, so a bullet that wrapped
    across two lines comes back out with a newline in the middle of it. Without
    this, "Cut p99 query latency from 400ms to 25ms by\\nredesigning the index
    layout" would not contain the line the labels name, and the test would fail
    on a line that is perfectly present on the page.
    """
    return " ".join(text.split())


def _matcher(phrase: str) -> re.Pattern[str]:
    r"""Case-insensitive match on a phrase, anchored at a word boundary.

    `\b` at the front only, not at both ends, so one phrase covers a word's
    whole family: "mentor" catches "mentored" and "mentoring", "deploy" catches
    "deployed", "consumer" catches "consumers". The leading boundary is what
    stops "rest" matching "interests", which is the same trap `_mentions` in
    eval/bullets.py exists to avoid.
    """
    return re.compile(rf"\b{re.escape(phrase)}", re.IGNORECASE)


@pytest.fixture(scope="module", autouse=True)
def _rendered() -> None:
    """Make sure the fixture exists before anything looks at it.

    `data/resumes/` is gitignored - 30 PDFs are build output, rebuilt from
    `profiles.json` on demand - so a fresh clone or a CI runner has the labels
    but no documents. Regenerating is safe to do from a test: the generator is
    seeded and reportlab is pinned to invariant output, so a rebuild is
    byte-identical to the run that produced the labels.

    Only an EMPTY directory is rebuilt, never an incomplete one. Healing a set
    of 29 PDFs would make the next test unable to fail: it would quietly
    recreate the missing document and then assert that 30 exist. A clone with
    nothing is a build step; a clone missing one file is a broken fixture, and
    the test is supposed to say so.
    """
    has_pdfs = RESUME_DIR.is_dir() and any(RESUME_DIR.glob(GENERATED_PDFS))
    if not has_pdfs or not PROFILES_JSON.exists() or not LABELS_JSON.exists():
        regenerate()


@pytest.fixture(scope="module")
def labels() -> dict:
    return json.loads(LABELS_JSON.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def profiles() -> list[dict]:
    return json.loads(PROFILES_JSON.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def pdf_names() -> set[str]:
    """What is actually on disk, from a directory listing.

    A listing rather than `Path.exists()` per name: NTFS is case-insensitive,
    so `exists()` returns True for "01-MARY.pdf" when the file is
    "01-mary.pdf", and the labels will later be matched against file names in a
    case-sensitive Postgres column. A check that only passes on Windows is
    worse than no check.
    """
    return {path.name for path in RESUME_DIR.glob(GENERATED_PDFS)}


@pytest.fixture(scope="module")
def pdf_text() -> dict[str, str]:
    """file_name -> the whole document's text, whitespace squashed.

    Read once for the whole module. Opening 30 PDFs per test would be 150
    opens for no new information, since nothing here writes to them.
    """
    texts: dict[str, str] = {}
    for path in sorted(RESUME_DIR.glob(GENERATED_PDFS)):
        with pymupdf.open(path) as document:
            texts[path.name] = _squash("\n".join(page.get_text() for page in document))
    return texts


# --- 1. the files exist ----------------------------------------------------


def test_thirty_pdfs_exist_and_labels_name_only_real_files(
    labels: dict, pdf_names: set[str]
) -> None:
    """30 PDFs on disk, and every file name in labels.json is one of them.

    The labels are the only link between a question and a document. A name in
    there that matches no file is a question whose answer key points at
    nothing, and Part 4 would score it as a retrieval miss.
    """
    assert len(pdf_names) == N_CANDIDATES

    referenced = {
        name
        for entry in labels.values()
        for key in ("relevant", "hard_negatives")
        for name in entry[key]
    }
    assert referenced <= pdf_names, sorted(referenced - pdf_names)


# --- 2. the evidence is on the page ---------------------------------------


def test_every_relevant_line_appears_in_its_pdf(
    labels: dict, profiles: list[dict], pdf_text: dict[str, str]
) -> None:
    """Each positive line is extractable from the PDF of the person who has it.

    Checked both ways round: the line is in the document, and the document is
    listed as relevant for that line's question. One without the other is
    still a broken fixture - a bullet no label claims is invisible to the
    score, and a label with no bullet behind it is an unanswerable question.
    """
    checked = 0
    for profile in profiles:
        # Fetched, not indexed: a missing document should fail as the sentence
        # above, not as a KeyError on a dict the reader has to go and find.
        text = pdf_text.get(profile["file_name"])
        assert text is not None, f"{profile['file_name']} has a profile but no PDF on disk"
        for entry in profile["positives"]:
            assert _squash(entry["text"]) in text, (
                f"{profile['file_name']} is labelled relevant for "
                f"{entry['question_id']} but its evidence line is not in the PDF: "
                f"{entry['text']!r}"
            )
            assert profile["file_name"] in labels[entry["question_id"]]["relevant"]
            checked += 1

    # The loop above proves nothing if `positives` is empty everywhere, which
    # an off-by-one in the generator could quietly produce.
    assert checked >= N_CANDIDATES, f"only {checked} positive lines across 30 resumes"


# --- 3. the traps are on the page too -------------------------------------


def test_every_hard_negative_line_appears_in_its_pdf(
    labels: dict, profiles: list[dict], pdf_text: dict[str, str]
) -> None:
    """Each hard negative is extractable too, and labelled as the trap it is.

    Hard negatives matter as much as positives here. A hard negative that
    never reached the page is a trap the search is never offered, so the eval
    reports that it resisted a temptation it never saw.
    """
    checked = 0
    for profile in profiles:
        # Fetched, not indexed: a missing document should fail as the sentence
        # above, not as a KeyError on a dict the reader has to go and find.
        text = pdf_text.get(profile["file_name"])
        assert text is not None, f"{profile['file_name']} has a profile but no PDF on disk"
        for entry in profile["negatives"]:
            assert _squash(entry["text"]) in text, (
                f"{profile['file_name']} is a labelled hard negative for "
                f"{entry['question_id']} but the near-miss line is not in the PDF: "
                f"{entry['text']!r}"
            )
            assert profile["file_name"] in labels[entry["question_id"]]["hard_negatives"]
            checked += 1

    assert checked >= N_CANDIDATES, f"only {checked} hard negative lines across 30 resumes"


# --- 4. the two lists never overlap ---------------------------------------


def test_no_file_is_both_relevant_and_hard_negative(labels: dict) -> None:
    """For one question, a person is either a right answer or a trap.

    If a file were both, the question would have no defensible score: counting
    that document as a hit and as a false positive are both correct, so
    precision would depend on which list the grader happened to read first.
    """
    for question_id, entry in labels.items():
        overlap = set(entry["relevant"]) & set(entry["hard_negatives"])
        assert not overlap, f"{question_id}: {sorted(overlap)}"


# --- 5. enough of each to measure -----------------------------------------


def test_every_question_has_enough_relevant_and_hard_negatives(labels: dict) -> None:
    """Floors, so no question's recall is computed from a handful of rows.

    Recall over 3 relevant documents moves in steps of 33 percentage points: a
    single ranking wobble looks like a collapse. The floors are the generator's
    own (`counts_ok` re-rolls until they hold), asserted here against the
    written labels rather than the in-memory profiles.
    """
    assert sorted(labels) == sorted(QUESTIONS), "labels.json does not cover Q01..Q10"

    for question_id, entry in labels.items():
        assert len(entry["relevant"]) >= MIN_POSITIVES, (
            f"{question_id}: {len(entry['relevant'])} relevant, need {MIN_POSITIVES}"
        )
        assert len(entry["hard_negatives"]) >= MIN_NEGATIVES, (
            f"{question_id}: {len(entry['hard_negatives'])} hard negatives, need {MIN_NEGATIVES}"
        )


# --- 6. the filler stays neutral ------------------------------------------


def test_no_filler_line_contains_a_question_key_phrase() -> None:
    """Padding must answer nothing. This is the check the skill tags can miss.

    Filler is filed under no question, so retrieving it counts as a miss. A
    filler line carrying a question's vocabulary is therefore not padding but
    an unfiled hard negative: the search would be penalised for finding
    something that genuinely looks like evidence, and the score would be
    measuring the fixture's sloppiness rather than the retrieval.

    The guard at the end is the part that keeps this test honest. A phrase list
    of ten harmless strings would pass over any filler at all, so each
    question's own positive lines must match at least one of its phrases -
    proof that KEY_PHRASES really is the vocabulary of the questions.
    """
    for question_id, phrases in KEY_PHRASES.items():
        for phrase in phrases:
            pattern = _matcher(phrase)
            for line in (*WORK_FILLER, *INTERESTS):
                assert not pattern.search(line), (
                    f"filler line {line!r} contains {question_id}'s key phrase {phrase!r}, "
                    f"so it answers a question it is not filed under"
                )

    assert sorted(KEY_PHRASES) == sorted(QUESTIONS), "KEY_PHRASES does not cover Q01..Q10"
    for question_id, phrases in KEY_PHRASES.items():
        patterns = [_matcher(phrase) for phrase in phrases]
        for _, text in POSITIVE[question_id]:
            assert any(pattern.search(text) for pattern in patterns), (
                f"{question_id}'s positive {text!r} matches none of its key phrases, "
                f"so the phrase list is not describing the question"
            )
