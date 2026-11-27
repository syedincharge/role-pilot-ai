"""Decide what each of the 30 fake people has, and write the labels.

This script makes no PDFs. It makes *decisions* and records them. Part 3 prints
PDFs from `data/profiles.json`, and Part 4 grades against `eval/labels.json`.
Both come from this one run, which is the point: the documents and the expected
results share a source, so they cannot drift apart. Generate the PDFs
independently and write the labels by hand, and the first edit to either
silently invalidates every score.

Run it with:

    uv run python -m scripts.generate_resumes

Determinism comes from one seeded `random.Random(SEED)` consumed in a fixed
order - never the module-level `random` functions, which share global state
with anything else that imports random and would make output depend on import
order. Re-running overwrites both files with byte-identical content.

Java comparison: a test-data builder, but one that emits its own expected
values alongside the fixtures.
"""

from __future__ import annotations

import json
import random
import re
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
# Rolls between P_POSITIVE and this get a trap line instead. One roll decides
# all three outcomes, so positive and hard negative are mutually exclusive for
# a given question: a person who genuinely did the work is a true match, and
# hanging a near-miss line on them as well would make the answer ambiguous.
P_NEGATIVE = 0.65

# Floors every question must clear, checked by counts_ok(). A question that
# drew 2 positives would yield a recall score computed from two rows, which is
# noise rather than measurement.
MIN_POSITIVES = 5
MIN_NEGATIVES = 3

# Filler count is drawn per person, so resumes come out at different lengths.
# Uniform length would flatter a chunker that happens to suit that one size,
# and real resumes run from one page to five.
FILLER_MIN = 3
FILLER_MAX = 26

# How many generic tags every resume carries, whatever the person can do.
GENERIC_SKILL_COUNT = 4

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

# Invented employers, consumed by Part 3 when it prints a page header. Checked
# at runtime against every answer skill: a company called "Kafka Systems" would
# answer Q02 from the letterhead, which is the one-question rule leaking in
# through document furniture rather than through a bullet.
COMPANIES = [
    "Northwind Logistics",
    "Ardent Payments",
    "Helio Systems",
    "Kestrel Analytics",
    "Lumen Retail",
    "Vantage Health",
]

# Deliberately generic. "Site Reliability Engineer" is left out: it implies the
# on-call work Q05 asks about, so it would read as evidence from a job title.
TITLES = [
    "Backend Engineer",
    "Senior Backend Engineer",
    "Software Engineer",
    "Staff Engineer",
    "Principal Engineer",
]

ROOT = Path(__file__).resolve().parents[1]
RESUME_DIR = ROOT / "data" / "resumes"
PROFILES_JSON = ROOT / "data" / "profiles.json"
LABELS_JSON = ROOT / "eval" / "labels.json"

# --- 2. build_profiles -----------------------------------------------------


def _people(rng: random.Random) -> list[tuple[str, str]]:
    """30 unique first/last pairs.

    Shuffling both lists and zipping gives 30 distinct names without rejection
    sampling, which would make the number of rng draws depend on how many
    collisions occurred and so break reproducibility across edits.
    """
    firsts = FIRST_NAMES[:]
    lasts = LAST_NAMES[:]
    rng.shuffle(firsts)
    rng.shuffle(lasts)
    return list(zip(firsts, lasts, strict=True))


def _entry(question_id: str, line: tuple[str, str]) -> dict[str, str]:
    """One assigned line, carrying the question it belongs to.

    The question id is stored rather than recovered from the text later. A
    reverse lookup would work today, because every line is unique to one
    question, but it would start returning the wrong answer the day two
    questions share wording - and the labels are the last place that should
    depend on an invariant held somewhere else.
    """
    section, text = line
    return {"question_id": question_id, "section": section, "text": text}


def build_profiles(rng: random.Random) -> list[dict]:
    """Roll each (person, question) pair and record what they get."""
    profiles: list[dict] = []
    for index, (first, last) in enumerate(_people(rng), start=1):
        profile: dict = {
            "file_name": f"{index:02d}-{first}-{last}.pdf".lower(),
            "name": f"{first} {last}",
            "email": f"{first}.{last}@example.com".lower(),
            "positives": [],
            "negatives": [],
            "filler": [],
            "skills": [],
        }
        for question_id in QUESTIONS:
            roll = rng.random()
            if roll < P_POSITIVE:
                profile["positives"].append(_entry(question_id, rng.choice(POSITIVE[question_id])))
            elif roll < P_NEGATIVE:
                profile["negatives"].append(
                    _entry(question_id, rng.choice(HARD_NEGATIVE[question_id]))
                )
        profile["filler"] = rng.sample(FILLER, rng.randint(FILLER_MIN, FILLER_MAX))
        profile["skills"] = _skills_for(profile)
        profiles.append(profile)
    return profiles


def _skills_for(profile: dict) -> list[str]:
    """GENERIC_SKILLS[:4] plus the skill behind each positive line.

    Positives only, as specified: a hard negative does not earn the tag. Order
    is preserved rather than sorted, so the generic tags stay first, and
    duplicates are dropped in case two positives share a skill.
    """
    tags = [*GENERIC_SKILLS[:GENERIC_SKILL_COUNT]]
    tags += [SKILL_FOR_QUESTION[entry["question_id"]] for entry in profile["positives"]]
    return list(dict.fromkeys(tags))


def _holders(profiles: list[dict], question_id: str, key: str) -> list[dict]:
    return [p for p in profiles if any(e["question_id"] == question_id for e in p[key])]


# --- 3. counts_ok ----------------------------------------------------------


def counts_ok(profiles: list[dict]) -> bool:
    """Does every question have enough people of each kind to score against?

    main() re-rolls until this passes rather than patching a short question in
    place. A patched set is no longer a sample from the stated probabilities -
    the repaired question would carry exactly its floor every time, while the
    others vary - and the eval is easier to reason about when every profile was
    drawn the same way.
    """
    for question_id in QUESTIONS:
        if len(_holders(profiles, question_id, "positives")) < MIN_POSITIVES:
            return False
        if len(_holders(profiles, question_id, "negatives")) < MIN_NEGATIVES:
            return False
    return True


# --- 4. build_labels -------------------------------------------------------


def build_labels(profiles: list[dict]) -> dict:
    """Who each question should return, and who it must not be fooled by.

    File names, not names or indexes: the file name is what Part 3 writes to
    disk and what the ingestion pipeline will carry through to a candidate row,
    so it is the one identifier that survives the whole round trip.
    """
    return {
        question_id: {
            "question": question,
            "relevant": [p["file_name"] for p in _holders(profiles, question_id, "positives")],
            "hard_negatives": [
                p["file_name"] for p in _holders(profiles, question_id, "negatives")
            ],
        }
        for question_id, question in QUESTIONS.items()
    }


def _validate(profiles: list[dict]) -> None:
    """Fail loudly rather than write plausible but wrong labels."""
    if len(profiles) != N_CANDIDATES:
        raise RuntimeError(f"expected {N_CANDIDATES} profiles, built {len(profiles)}")

    for key in ("file_name", "name", "email"):
        values = [p[key] for p in profiles]
        if len(set(values)) != len(values):
            raise RuntimeError(f"duplicate {key} across profiles")

    skills = set(SKILL_FOR_QUESTION.values())
    for text in [*COMPANIES, *TITLES]:
        for skill in skills:
            if re.search(rf"\b{re.escape(skill)}\b", text, re.IGNORECASE):
                raise RuntimeError(f"{text!r} names the answer skill {skill!r}")

    for profile in profiles:
        answered = {e["question_id"] for e in profile["positives"]}
        trapped = {e["question_id"] for e in profile["negatives"]}
        if overlap := answered & trapped:
            raise RuntimeError(f"{profile['file_name']}: both kinds for {sorted(overlap)}")
        if not FILLER_MIN <= len(profile["filler"]) <= FILLER_MAX:
            raise RuntimeError(f"{profile['file_name']}: {len(profile['filler'])} filler lines")
        if len(set(profile["filler"])) != len(profile["filler"]):
            raise RuntimeError(f"{profile['file_name']}: repeated filler line")
        if profile["skills"] != _skills_for(profile):
            raise RuntimeError(f"{profile['file_name']}: skills do not match its positives")


def _write_json(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # sort_keys and a trailing newline so the file is diffable: a changed
    # assignment should show as a changed assignment, not key-order churn.
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


# --- 5. main ---------------------------------------------------------------


def main() -> None:
    rng = random.Random(SEED)
    profiles = build_profiles(rng)
    rolls = 1
    while not counts_ok(profiles):
        profiles = build_profiles(rng)
        rolls += 1

    _validate(profiles)
    RESUME_DIR.mkdir(parents=True, exist_ok=True)
    _write_json(PROFILES_JSON, profiles)
    _write_json(LABELS_JSON, build_labels(profiles))

    labels = build_labels(profiles)
    for question_id in QUESTIONS:
        relevant = len(labels[question_id]["relevant"])
        negatives = len(labels[question_id]["hard_negatives"])
        print(f"{question_id}: {relevant} relevant, {negatives} hard negatives")

    print()
    print(f"seed {SEED}, {len(profiles)} profiles, {rolls} roll(s) to satisfy counts_ok")
    print(f"profiles -> {PROFILES_JSON.relative_to(ROOT)}")
    print(f"labels   -> {LABELS_JSON.relative_to(ROOT)}")
    print(f"pdfs     -> {RESUME_DIR.relative_to(ROOT)}  (written in Part 3)")
    lengths = sorted(len(p["filler"]) + len(p["positives"]) + len(p["negatives"]) for p in profiles)
    print(
        f"resume length: {lengths[0]} to {lengths[-1]} lines, median {lengths[len(lengths) // 2]}"
    )


if __name__ == "__main__":
    main()
