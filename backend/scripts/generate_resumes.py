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
from collections import Counter
from pathlib import Path

from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate

from eval.bullets import (
    GENERIC_SKILLS,
    HARD_NEGATIVE,
    INTERESTS,
    POSITIVE,
    QUESTIONS,
    SKILL_FOR_QUESTION,
    WORK_FILLER,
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

# Work-filler count is drawn per person, so resumes come out at different
# lengths. Uniform length would flatter a chunker that happens to suit that one
# size, and real resumes run from one page to five.
WORK_FILLER_MIN = 4
WORK_FILLER_MAX = 16

# Hobbies. A real Interests section is a footnote, so this one is too; the
# padding that makes retrieval hard is WORK_FILLER, and it sits in Experience.
INTERESTS_MIN = 2
INTERESTS_MAX = 4

# How many generic tags every resume carries, whatever the person can do.
GENERIC_SKILL_COUNT = 4

# Decoy tags: answer skills for questions this person has NO positive line for.
#
# Without them the Skills section is the answer key. Every tag there would be
# backed by a bullet, so matching "Kafka" against the skills list alone would
# score a perfect Q02 without reading a word of evidence, and the eval would be
# measuring the keyword filter it exists to defeat. Real resumes list skills
# the body never demonstrates, so the decoys are realistic as well as
# necessary: a tag now means "claims it", and only the bullets prove it.
DECOY_SKILL_MIN = 2
DECOY_SKILL_MAX = 3

# How many jobs a person's Experience section is split across, and how long
# each one lasted. One undated list of bullets is not a resume: the dates and
# the company boundaries are exactly the furniture a real extractor has to
# chunk around, so the fixture has to contain them.
JOBS_MIN = 2
JOBS_MAX = 3
TENURE_MONTHS_MIN = 18
TENURE_MONTHS_MAX = 54

# "Today" for the most recent job, which ends at Present.
TODAY = (2026, 11)

MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

# Share of the bullets each job gets, most recent first. Front-loaded because
# recent jobs carry more detail on a real resume, and because it puts most of
# the evidence in the longest list, where it is hardest to spot.
BULLET_SHARES: dict[int, tuple[float, ...]] = {
    2: (0.6, 0.4),
    3: (0.45, 0.35, 0.2),
}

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

# Deliberately generic, and ordered junior to senior: an earlier job takes an
# earlier rung, so a career reads forwards. "Site Reliability Engineer" is left
# out because it implies the on-call work Q05 asks about, which would read as
# evidence from a job title.
TITLE_LADDER = [
    "Software Engineer",
    "Backend Engineer",
    "Senior Backend Engineer",
    "Staff Engineer",
    "Principal Engineer",
]

# One Education line per resume, so the document has the section every real
# resume has. Invented institutions, checked against the answer skills
# alongside the companies and titles.
DEGREES = [
    "BSc Computer Science",
    "BEng Software Engineering",
    "MSc Information Systems",
    "BSc Mathematics and Computing",
]

INSTITUTIONS = [
    "Ironbridge University",
    "Westmoor College",
    "Calder Valley University",
    "Saltmarsh Institute of Technology",
    "Fennwick University",
]

# Make reportlab's output byte-reproducible. By default it stamps each PDF with
# the current time and a random document id, so regenerating the same resume
# produces different bytes - and therefore a different sha-256. Step 4 keys
# duplicate detection on a file_hash, so unstable bytes would mean re-running
# this script silently defeats the guard: the "same" PDF would ingest again as
# a new candidate instead of being rejected.
rl_config.invariant = 1

ROOT = Path(__file__).resolve().parents[1]
RESUME_DIR = ROOT / "data" / "resumes"

# The names render_pdf writes: "01-mary-stroustrup.pdf". Everything that counts
# the corpus globs THIS rather than "*.pdf", so a real resume dropped into the
# folder by hand to try the pipeline on is not mistaken for generated output.
GENERATED_PDFS = "[0-9][0-9]-*.pdf"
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
            "work_filler": [],
            "interests": [],
            "decoy_skills": [],
            "skills": [],
            "jobs": [],
        }
        for question_id in QUESTIONS:
            roll = rng.random()
            if roll < P_POSITIVE:
                profile["positives"].append(_entry(question_id, rng.choice(POSITIVE[question_id])))
            elif roll < P_NEGATIVE:
                profile["negatives"].append(
                    _entry(question_id, rng.choice(HARD_NEGATIVE[question_id]))
                )
        profile["work_filler"] = rng.sample(
            WORK_FILLER, rng.randint(WORK_FILLER_MIN, WORK_FILLER_MAX)
        )
        profile["interests"] = rng.sample(INTERESTS, rng.randint(INTERESTS_MIN, INTERESTS_MAX))
        profile["decoy_skills"] = _decoy_skills(rng, profile)
        profile["skills"] = _skills_for(profile)
        profile["jobs"] = _jobs(rng, profile)
        profiles.append(profile)
    return profiles


def _decoy_skills(rng: random.Random, profile: dict) -> list[str]:
    """Answer skills the person has no evidence for: 2 or 3 of them.

    Drawn only from questions with no positive line, so a decoy never shadows
    real evidence - "Kafka" as a decoy on someone who did write consumers would
    be true, not a trap. Someone holding positives for nearly every question
    simply gets fewer decoys, which is what the `min` is for.
    """
    answered = {entry["question_id"] for entry in profile["positives"]}
    available = sorted(
        SKILL_FOR_QUESTION[question_id] for question_id in QUESTIONS if question_id not in answered
    )
    wanted = rng.randint(DECOY_SKILL_MIN, DECOY_SKILL_MAX)
    return sorted(rng.sample(available, min(wanted, len(available))))


def _minus_months(point: tuple[int, int], months: int) -> tuple[int, int]:
    """Walk a (year, month) pair backwards. Months run 1-12, hence the -1/+1."""
    year, month = point
    total = year * 12 + (month - 1) - months
    return total // 12, total % 12 + 1


def _month_year(point: tuple[int, int]) -> str:
    year, month = point
    return f"{MONTHS[month - 1]} {year}"


def _split_sizes(total: int, buckets: int) -> list[int]:
    """How many bullets each job gets, most recent first, every job at least 1."""
    sizes = [max(1, round(share * total)) for share in BULLET_SHARES[buckets]]
    # Rounding and the floor of 1 can overshoot the pool; take the surplus off
    # the longest job, which can always spare it, and give it any shortfall.
    while sum(sizes) > total:
        sizes[sizes.index(max(sizes))] -= 1
    sizes[0] += total - sum(sizes)
    return sizes


def _jobs(rng: random.Random, profile: dict) -> list[dict]:
    """Split this person's experience lines across 2 or 3 dated jobs.

    The bullets are shuffled before they are split, which is the whole point of
    the work filler: a positive can land anywhere in any job, surrounded by
    ordinary work. Sorting or grouping them - evidence first, filler after -
    would hand the retriever a position cue no real resume gives it.

    The job list is stored in profiles.json rather than assembled while the PDF
    is printed, so the document still contains exactly what the profile says it
    does, and Part 4 can read an employment history without re-running this.
    """
    index = int(profile["file_name"][:2])
    assigned = [*profile["positives"], *profile["negatives"]]
    bullets = [e["text"] for e in assigned if e["section"] == "experience"]
    bullets += profile["work_filler"]
    rng.shuffle(bullets)

    count = rng.randint(JOBS_MIN, JOBS_MAX)
    # Start high enough up the ladder that every earlier job can take a lower
    # rung. Without the floor, index 5 would be a "Software Engineer" at both
    # of its jobs, which reads like a typo rather than a career.
    rung = max(index % len(TITLE_LADDER), count - 1)
    cursor = TODAY
    jobs: list[dict] = []
    for offset, size in enumerate(_split_sizes(len(bullets), count)):
        start = _minus_months(cursor, rng.randint(TENURE_MONTHS_MIN, TENURE_MONTHS_MAX))
        jobs.append(
            {
                # Companies walk backwards through the list, so the current
                # employer is the one in the page header and the earlier ones
                # are always different from it.
                "company": COMPANIES[(index - offset) % len(COMPANIES)],
                "title": TITLE_LADDER[max(0, rung - offset)],
                "start": _month_year(start),
                "end": "Present" if offset == 0 else _month_year(cursor),
                "bullets": bullets[:size],
            }
        )
        bullets = bullets[size:]
        cursor = start
    return jobs


def _skills_for(profile: dict) -> list[str]:
    """GENERIC_SKILLS[:4], the skill behind each positive line, plus the decoys.

    Earned tags come from positives only: a hard negative does not earn one.
    The decoys are unearned by design - see DECOY_SKILL_MIN - and are sorted in
    among the earned tags rather than appended, so position cannot tell them
    apart. The generic tags stay first, and duplicates are dropped in case two
    positives share a skill.
    """
    tags = [*GENERIC_SKILLS[:GENERIC_SKILL_COUNT]]
    earned = [SKILL_FOR_QUESTION[entry["question_id"]] for entry in profile["positives"]]
    claimed = sorted([*earned, *profile["decoy_skills"]])
    return list(dict.fromkeys([*tags, *claimed]))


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
    for text in [*COMPANIES, *TITLE_LADDER, *DEGREES, *INSTITUTIONS]:
        for skill in skills:
            if re.search(rf"\b{re.escape(skill)}\b", text, re.IGNORECASE):
                raise RuntimeError(f"{text!r} names the answer skill {skill!r}")

    for profile in profiles:
        answered = {e["question_id"] for e in profile["positives"]}
        trapped = {e["question_id"] for e in profile["negatives"]}
        if overlap := answered & trapped:
            raise RuntimeError(f"{profile['file_name']}: both kinds for {sorted(overlap)}")
        if not WORK_FILLER_MIN <= len(profile["work_filler"]) <= WORK_FILLER_MAX:
            raise RuntimeError(
                f"{profile['file_name']}: {len(profile['work_filler'])} work filler lines"
            )
        if not INTERESTS_MIN <= len(profile["interests"]) <= INTERESTS_MAX:
            raise RuntimeError(f"{profile['file_name']}: {len(profile['interests'])} interests")
        for key in ("work_filler", "interests"):
            if len(set(profile[key])) != len(profile[key]):
                raise RuntimeError(f"{profile['file_name']}: repeated {key} line")
        if profile["skills"] != _skills_for(profile):
            raise RuntimeError(f"{profile['file_name']}: skills do not match its positives")

        # A decoy must have no evidence behind it, or it is not a decoy: it is
        # a second right answer that the labels know nothing about.
        earned = {SKILL_FOR_QUESTION[e["question_id"]] for e in profile["positives"]}
        if leaked := sorted(earned & set(profile["decoy_skills"])):
            raise RuntimeError(f"{profile['file_name']}: decoy skills with evidence: {leaked}")
        if not JOBS_MIN <= len(profile["jobs"]) <= JOBS_MAX:
            raise RuntimeError(f"{profile['file_name']}: {len(profile['jobs'])} jobs")
        if any(not job["bullets"] for job in profile["jobs"]):
            raise RuntimeError(f"{profile['file_name']}: a job has no bullets")

        # Every experience line is printed exactly once across the jobs. This
        # is the check that matters most: a positive dropped by the split would
        # be a label pointing at a bullet that no PDF contains.
        placed = Counter(text for job in profile["jobs"] for text in job["bullets"])
        expected = Counter(
            [
                e["text"]
                for e in (*profile["positives"], *profile["negatives"])
                if e["section"] == "experience"
            ]
            + profile["work_filler"]
        )
        if placed != expected:
            raise RuntimeError(f"{profile['file_name']}: jobs do not hold its experience lines")


def _write_json(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # sort_keys and a trailing newline so the file is diffable: a changed
    # assignment should show as a changed assignment, not key-order churn.
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


# --- 5. render_pdf ---------------------------------------------------------


def _education(profile: dict) -> str:
    """The single Education line, chosen by the index in the file name.

    Indexed, NOT drawn from `rng`. A draw here would consume numbers from the
    same stream build_profiles uses, so adding a line of page furniture would
    silently change every assignment, and the labels written in the same run
    would still agree with the PDFs while no longer being the set that was
    reviewed. Indexing is stable: the same profile always gets the same degree,
    and the random stream is untouched.
    """
    index = int(profile["file_name"][:2])
    degree = DEGREES[index % len(DEGREES)]
    institution = INSTITUTIONS[index % len(INSTITUTIONS)]
    return f"{degree}, {institution}, {2008 + index % 12}"


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "name": ParagraphStyle(
            "name", parent=base["Title"], fontSize=18, spaceAfter=2, alignment=TA_LEFT
        ),
        "contact": ParagraphStyle("contact", parent=base["Normal"], fontSize=9.5, spaceAfter=14),
        "heading": ParagraphStyle(
            "heading",
            parent=base["Heading2"],
            fontSize=11,
            spaceBefore=12,
            spaceAfter=4,
            textColor=colors.HexColor("#1f2933"),
        ),
        "bullet": ParagraphStyle(
            "bullet", parent=base["Normal"], fontSize=10, leading=14, spaceAfter=2
        ),
        "skills": ParagraphStyle("skills", parent=base["Normal"], fontSize=10, leading=14),
        "job": ParagraphStyle("job", parent=base["Normal"], fontSize=10.5, spaceBefore=8),
        "dates": ParagraphStyle(
            "dates",
            parent=base["Normal"],
            fontSize=9,
            spaceAfter=4,
            textColor=colors.HexColor("#5a6673"),
        ),
    }


def render_pdf(profile: dict) -> Path:
    """Print one resume to RESUME_DIR / profile["file_name"].

    Platypus rather than a raw canvas: resumes run from 9 to 33 lines here, so
    they are one to three pages, and a flowable document paginates by itself. A
    canvas would need manual y-tracking and would silently overflow the page -
    which in this fixture means a line that the labels say exists but no
    extractor can find, i.e. a false failure in Part 4 caused by the generator.

    Every line from the profile is printed and nothing is invented, so the text
    in the PDF is exactly what profiles.json says it is - down to which job
    each experience bullet sits under, which build_profiles decided.
    """
    path = RESUME_DIR / profile["file_name"]
    current = profile["jobs"][0]
    style = _styles()

    story: list = [
        Paragraph(profile["name"], style["name"]),
        Paragraph(
            f"{current['title']} &middot; {current['company']} &middot; {profile['email']}",
            style["contact"],
        ),
        Paragraph("Skills", style["heading"]),
        Paragraph(", ".join(profile["skills"]), style["skills"]),
        Paragraph("Experience", style["heading"]),
    ]

    # One block per job: who, where, when, then its bullets. Evidence and work
    # filler are already interleaved inside each job's list by _jobs().
    for job in profile["jobs"]:
        story.append(Paragraph(f"<b>{job['title']}</b>, {job['company']}", style["job"]))
        story.append(Paragraph(f"{job['start']} &ndash; {job['end']}", style["dates"]))
        story.extend(Paragraph(text, style["bullet"], bulletText="•") for text in job["bullets"])

    # The sections the remaining lines declared in Part 1. Experience is
    # already printed above, job by job.
    assigned = [*profile["positives"], *profile["negatives"]]
    for section in ("projects", "certifications"):
        texts = [e["text"] for e in assigned if e["section"] == section]
        if not texts:
            continue
        story.append(Paragraph(section.title(), style["heading"]))
        story.extend(Paragraph(text, style["bullet"], bulletText="•") for text in texts)

    story.append(Paragraph("Education", style["heading"]))
    story.append(Paragraph(_education(profile), style["bullet"]))

    if profile["interests"]:
        story.append(Paragraph("Interests", style["heading"]))
        story.extend(
            Paragraph(text, style["bullet"], bulletText="•") for text in profile["interests"]
        )

    SimpleDocTemplate(
        str(path),
        pagesize=LETTER,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54,
        title=f"{profile['name']} - resume",
        author=profile["name"],
        subject="RolePilot evaluation fixture",
    ).build(story)
    return path


def _check_labels_match_pdfs(labels: dict) -> None:
    """Every file name in labels.json must name a PDF that really exists.

    Compared against a directory listing, not with `Path.exists()`. NTFS is
    case-insensitive, so `exists()` happily returns True for "01-MARY.pdf" when
    the file on disk is "01-mary.pdf" - and Part 4 will match label strings
    against ingested file names exactly, on a case-sensitive Postgres column.
    A check that passes on Windows and fails in CI is worse than no check.
    """
    on_disk = {path.name for path in RESUME_DIR.glob(GENERATED_PDFS)}
    referenced = {
        name
        for entry in labels.values()
        for key in ("relevant", "hard_negatives")
        for name in entry[key]
    }
    if missing := sorted(referenced - on_disk):
        raise RuntimeError(f"labels reference {len(missing)} PDFs that do not exist: {missing}")
    if orphans := sorted(on_disk - referenced):
        # Not fatal: a person with neither a positive nor a hard negative for
        # any question is legitimate - a pure-filler resume that should match
        # nothing. Worth printing, because a large number means the rolls went
        # wrong rather than that one person got unlucky.
        print(f"note: {len(orphans)} resume(s) referenced by no label: {', '.join(orphans)}")


# --- 6. main ---------------------------------------------------------------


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
    written = [render_pdf(profile) for profile in profiles]
    _check_labels_match_pdfs(labels)

    for question_id in QUESTIONS:
        relevant = len(labels[question_id]["relevant"])
        negatives = len(labels[question_id]["hard_negatives"])
        print(f"{question_id}: {relevant} relevant, {negatives} hard negatives")

    print()
    print(f"seed {SEED}, {len(profiles)} profiles, {rolls} roll(s) to satisfy counts_ok")
    print(f"profiles -> {PROFILES_JSON.relative_to(ROOT)}")
    print(f"labels   -> {LABELS_JSON.relative_to(ROOT)}")
    print(f"pdfs     -> {RESUME_DIR.relative_to(ROOT)}  ({len(written)} written)")
    lengths = sorted(
        len(p["work_filler"]) + len(p["interests"]) + len(p["positives"]) + len(p["negatives"])
        for p in profiles
    )
    print(
        f"resume length: {lengths[0]} to {lengths[-1]} lines, median {lengths[len(lengths) // 2]}"
    )


if __name__ == "__main__":
    main()
