"""Decide what each of the 30 fake people has, and write the answer key.

This script makes no PDFs. It makes *decisions* and records them. Part 3 prints
PDFs from this same answer key, which is the whole point: the documents and the
expected results come from one source, so they cannot drift apart. If the PDFs
were generated independently and the key written by hand, the first edit to
either would silently invalidate every score.

Run it with:

    uv run python -m scripts.generate_resumes

Determinism comes from one seeded `random.Random(SEED)` consumed in a fixed
order - never the module-level `random` functions, which share global state with
anything else that imports random and would make the output depend on import
order. Re-running overwrites the key with byte-identical content.

Java comparison: a test-data builder, but one that emits its own expected
values alongside the fixtures.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from eval.bullets import (
    FILLER,
    GENERIC_SKILLS,
    HARD_NEGATIVE,
    POSITIVE,
    QUESTIONS,
    SKILL_FOR_QUESTION,
)

# --- 1. Constants ----------------------------------------------------------

SEED = 42
N_CANDIDATES = 30

# The chance a person really has the skill a question asks about.
P_POSITIVE = 0.40
# The chance they get a trap line for that question instead. Positive and
# negative are mutually exclusive for one question: a person who genuinely did
# the work is a true match, and hanging a "looks like it but isn't" line on them
# would make the expected answer ambiguous.
P_NEGATIVE = 0.25

# Floors, enforced after the random pass. At P_POSITIVE=0.40 over 30 people a
# question expects 12 positives, so these rarely bind - but "rarely" is not
# "never", and a question that drew 2 positives would produce a recall score
# computed from two rows, which is noise rather than measurement.
MIN_POSITIVES = 5
MIN_NEGATIVES = 3

# How much neutral padding each resume carries. Filler exists so a resume reads
# like a document rather than a list of answers.
FILLER_PER_RESUME = 4
# Noise tags on top of the skills implied by the assigned lines.
GENERIC_SKILLS_PER_RESUME = 3

FIRST_NAMES = [
    "Ada",
    "Grace",
    "Alan",
    "Katherine",
    "Linus",
    "Margaret",
    "Dennis",
    "Barbara",
    "Ken",
    "Radia",
    "Guido",
    "Frances",
    "James",
    "Jean",
    "Bjarne",
    "Adele",
    "Donald",
    "Hedy",
    "Edsger",
    "Mary",
    "Niklaus",
    "Sophie",
    "Tony",
    "Carol",
    "Vint",
    "Erna",
    "Leslie",
    "Shafi",
    "Yukihiro",
    "Anita",
]

LAST_NAMES = [
    "Lovelace",
    "Hopper",
    "Turing",
    "Johnson",
    "Torvalds",
    "Hamilton",
    "Ritchie",
    "Liskov",
    "Thompson",
    "Perlman",
    "Rossum",
    "Allen",
    "Gosling",
    "Bartik",
    "Stroustrup",
    "Goldberg",
    "Knuth",
    "Lamarr",
    "Dijkstra",
    "Keller",
    "Wirth",
    "Wilson",
    "Hoare",
    "Shaw",
    "Cerf",
    "Hoover",
    "Lamport",
    "Goldwasser",
    "Matsumoto",
    "Borg",
]

# Invented employers. Checked at runtime against every answer skill: a company
# called "Kafka Systems" would put that token in the header of a resume that is
# not supposed to answer Q02, which is the one-question rule leaking in via
# document furniture rather than via a bullet.
COMPANIES = [
    "Northwind Logistics",
    "Ardent Payments",
    "Helio Systems",
    "Kestrel Analytics",
    "Lumen Retail",
    "Vantage Health",
]

# Deliberately generic. "Site Reliability Engineer" is left out: it implies the
# on-call work Q05 asks about, so it would read as evidence from the job title
# alone.
TITLES = [
    "Backend Engineer",
    "Senior Backend Engineer",
    "Software Engineer",
    "Staff Engineer",
    "Principal Engineer",
]

ROOT = Path(__file__).resolve().parents[1]
RESUME_DIR = ROOT / "data" / "resumes"
ANSWER_KEY = ROOT / "data" / "answer_key.json"

# The order sections are printed in, and the heading filler is filed under.
SECTION_ORDER = ("experience", "projects", "certifications", "interests")

# --- 2. The decisions ------------------------------------------------------


@dataclass
class Candidate:
    """One fake person: who they are, what their resume says, and the truth.

    `truth` is the answer key proper - "positive", "hard_negative" or "absent"
    per question. `sections` is what Part 3 prints. Keeping both on one object
    is what guarantees the PDF and the expectation agree.
    """

    candidate_id: int
    full_name: str
    email: str
    title: str
    company: str
    pdf_name: str
    skills: list[str] = field(default_factory=list)
    sections: dict[str, list[str]] = field(default_factory=dict)
    truth: dict[str, str] = field(default_factory=dict)

    def add(self, section: str, text: str) -> None:
        self.sections.setdefault(section, []).append(text)


def _people(rng: random.Random) -> list[tuple[str, str]]:
    """30 unique first/last pairs.

    Shuffling both lists and zipping them gives 30 distinct names without
    rejection sampling, which would make the number of rng draws depend on how
    many collisions happened and so break reproducibility across edits.
    """
    firsts = FIRST_NAMES[:]
    lasts = LAST_NAMES[:]
    rng.shuffle(firsts)
    rng.shuffle(lasts)
    return list(zip(firsts, lasts, strict=True))


def _assign_lines(rng: random.Random) -> list[Candidate]:
    """The random pass: roll each (person, question) pair independently."""
    candidates: list[Candidate] = []
    for index, (first, last) in enumerate(_people(rng), start=1):
        slug = f"{first}-{last}".lower()
        candidate = Candidate(
            candidate_id=index,
            full_name=f"{first} {last}",
            email=f"{first}.{last}@example.com".lower(),
            title=rng.choice(TITLES),
            company=rng.choice(COMPANIES),
            pdf_name=f"{index:02d}-{slug}.pdf",
        )
        for question_id in QUESTIONS:
            roll = rng.random()
            if roll < P_POSITIVE:
                candidate.truth[question_id] = "positive"
            elif roll < P_POSITIVE + P_NEGATIVE:
                candidate.truth[question_id] = "hard_negative"
            else:
                candidate.truth[question_id] = "absent"
        candidates.append(candidate)
    return candidates


def _holders(candidates: list[Candidate], question_id: str, label: str) -> list[Candidate]:
    return [c for c in candidates if c.truth[question_id] == label]


def _enforce_minimums(candidates: list[Candidate]) -> list[str]:
    """Top up any question that drew too few positives or hard negatives.

    Positives are filled first, and only from people who have nothing for that
    question - never by converting a hard negative, which would rob the other
    floor and could leave the question unable to satisfy both. Candidates are
    taken in id order rather than at random so the repair is reproducible.
    """
    repairs: list[str] = []
    for question_id in QUESTIONS:
        for label, floor in (("positive", MIN_POSITIVES), ("hard_negative", MIN_NEGATIVES)):
            short = floor - len(_holders(candidates, question_id, label))
            if short <= 0:
                continue
            spare = [c for c in candidates if c.truth[question_id] == "absent"]
            if len(spare) < short:
                raise RuntimeError(
                    f"{question_id}: cannot reach {floor} {label} lines, "
                    f"only {len(spare)} candidates are free"
                )
            for candidate in spare[:short]:
                candidate.truth[question_id] = label
            repairs.append(f"{question_id} {label} +{short}")
    return repairs


def _write_lines(candidates: list[Candidate], rng: random.Random) -> None:
    """Turn the truth table into actual resume text.

    Both positive and hard-negative holders get the question's skill tag. That
    is deliberate: a skills filter must not be able to separate them, so the
    text is the only thing that can.
    """
    for candidate in candidates:
        tags: list[str] = []
        for question_id in QUESTIONS:
            label = candidate.truth[question_id]
            if label == "absent":
                continue
            pool = POSITIVE[question_id] if label == "positive" else HARD_NEGATIVE[question_id]
            section, text = rng.choice(pool)
            candidate.add(section, text)
            tags.append(SKILL_FOR_QUESTION[question_id])

        for text in rng.sample(FILLER, FILLER_PER_RESUME):
            candidate.add("interests", text)

        tags.extend(rng.sample(GENERIC_SKILLS, GENERIC_SKILLS_PER_RESUME))
        # Sorted and de-duplicated: a person assigned two questions that share a
        # tag should not carry it twice, and a stable order keeps the JSON diff
        # readable when only the assignment changes.
        candidate.skills = sorted(set(tags))
        candidate.sections = {
            section: candidate.sections[section]
            for section in SECTION_ORDER
            if section in candidate.sections
        }


def build() -> list[Candidate]:
    """The full plan. Same seed in, same plan out."""
    rng = random.Random(SEED)
    candidates = _assign_lines(rng)
    _enforce_minimums(candidates)
    _write_lines(candidates, rng)
    _validate(candidates)
    return candidates


# --- 3. The answer key -----------------------------------------------------


def expected_candidate_ids(candidates: list[Candidate], question_id: str) -> list[int]:
    """The answer key for one question: who genuinely has it."""
    return [c.candidate_id for c in _holders(candidates, question_id, "positive")]


def as_answer_key(candidates: list[Candidate]) -> dict[str, object]:
    """The serialisable form. Part 3 and the grader both read this."""
    return {
        "seed": SEED,
        "n_candidates": N_CANDIDATES,
        "p_positive": P_POSITIVE,
        "p_negative": P_NEGATIVE,
        "min_positives": MIN_POSITIVES,
        "min_negatives": MIN_NEGATIVES,
        "questions": dict(QUESTIONS),
        "skill_for_question": dict(SKILL_FOR_QUESTION),
        "expected": {
            question_id: {
                "positive": expected_candidate_ids(candidates, question_id),
                "hard_negative": [
                    c.candidate_id for c in _holders(candidates, question_id, "hard_negative")
                ],
            }
            for question_id in QUESTIONS
        },
        "candidates": [asdict(c) for c in candidates],
    }


def write_answer_key(candidates: list[Candidate]) -> Path:
    ANSWER_KEY.parent.mkdir(parents=True, exist_ok=True)
    RESUME_DIR.mkdir(parents=True, exist_ok=True)
    # sort_keys and a trailing newline so the file is diffable: a change in the
    # assignment should show as a change in the assignment, not as churn.
    ANSWER_KEY.write_text(
        json.dumps(as_answer_key(candidates), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return ANSWER_KEY


# --- 4. Checks -------------------------------------------------------------


def _validate(candidates: list[Candidate]) -> None:
    """Fail loudly rather than write a plausible but wrong answer key."""
    if len(candidates) != N_CANDIDATES:
        raise RuntimeError(f"expected {N_CANDIDATES} candidates, built {len(candidates)}")

    for field_name in ("full_name", "email", "pdf_name"):
        values = [getattr(c, field_name) for c in candidates]
        if len(set(values)) != len(values):
            raise RuntimeError(f"duplicate {field_name} across candidates")

    skills = set(SKILL_FOR_QUESTION.values())
    for text in [*COMPANIES, *TITLES]:
        for skill in skills:
            if re.search(rf"\b{re.escape(skill)}\b", text, re.IGNORECASE):
                raise RuntimeError(f"{text!r} names the answer skill {skill!r}")

    for question_id in QUESTIONS:
        positives = len(_holders(candidates, question_id, "positive"))
        negatives = len(_holders(candidates, question_id, "hard_negative"))
        if positives < MIN_POSITIVES:
            raise RuntimeError(f"{question_id}: {positives} positives < {MIN_POSITIVES}")
        if negatives < MIN_NEGATIVES:
            raise RuntimeError(f"{question_id}: {negatives} negatives < {MIN_NEGATIVES}")

    for candidate in candidates:
        assigned = sum(1 for label in candidate.truth.values() if label != "absent")
        printed = sum(len(lines) for lines in candidate.sections.values())
        if printed != assigned + FILLER_PER_RESUME:
            raise RuntimeError(
                f"candidate {candidate.candidate_id}: {printed} printed lines for "
                f"{assigned} assigned + {FILLER_PER_RESUME} filler"
            )


def main() -> None:
    candidates = build()
    path = write_answer_key(candidates)

    print(f"seed {SEED}, {len(candidates)} candidates")
    print(f"answer key -> {path.relative_to(ROOT)}")
    print(f"pdf target -> {RESUME_DIR.relative_to(ROOT)}  (written in Part 3)")
    print()
    print(f"{'id':<5}{'pos':>4}{'neg':>5}{'abs':>5}  question")
    for question_id, question in QUESTIONS.items():
        positives = len(_holders(candidates, question_id, "positive"))
        negatives = len(_holders(candidates, question_id, "hard_negative"))
        print(
            f"{question_id:<5}{positives:>4}{negatives:>5}"
            f"{N_CANDIDATES - positives - negatives:>5}  {question}"
        )
    print()
    lines = sum(len(v) for c in candidates for v in c.sections.values())
    print(f"lines printed across all resumes : {lines}")
    print(f"mean lines per resume            : {lines / len(candidates):.1f}")
    print("validation: passed")


if __name__ == "__main__":
    main()
