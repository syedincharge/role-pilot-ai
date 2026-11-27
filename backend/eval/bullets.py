"""The line library: every sentence a fake resume can be built from.

Java comparison: a fixture or seed class, but the fixtures carry their own
expected answers, so the grader needs no separate answer key.

Why a fixed library rather than generated or real resumes:

- **We know the right answer.** Each line is filed under the question it
  answers, so "did the search find the right chunk" is a lookup, not a
  judgement call. Nothing here is graded by an LLM.
- **It is reproducible.** The same lines build the same resumes and produce the
  same scores, so a fall in recall means retrieval changed, not that the test
  data drifted.
- **No real PII.** Grading a matching engine on real resumes means keeping real
  people's data in a fixture. Every line below is invented.

Three kinds of line:

- POSITIVE - real evidence. It SHOULD be retrieved for its question.
- HARD_NEGATIVE - looks related, must NOT count. It shares the question's
  vocabulary while failing its substance: "Published audit events to Kafka from
  a producer" is Kafka work, but it is not consumer work.
- WORK_FILLER - ordinary engineering work. Filed under no question;
  retrieving it is a miss. It goes under *experience*, interleaved with the
  positives and hard negatives.
- INTERESTS - a short hobbies list, 2 to 4 lines per resume.

The hard negatives carry the weight. A keyword search scores well on positives
alone, because the question's own words sit right there in the text. Only the
hard negatives separate a search that understands the question from one that
matches strings - which is what the hybrid of `resume_chunks.tsv` and
`resume_chunks.embedding` exists to do.

**Why the padding is work, not hobbies.** The filler's job is to make the
evidence hard to find. Pile it all into an "Interests" section and it does the
opposite: Experience shrinks to a handful of lines, and any search that looks
at experience at all lands on a positive, so recall measures the layout rather
than the retrieval. Put "Fixed production bugs reported by the support team"
next to "Wrote Kafka consumers that processed 1.2 million events per day" and
the chunk ranker has to earn it. Hobbies stay, because real resumes have them,
but 2 to 4 lines of them - not twenty.

**The one-question rule.** A line may answer exactly one question. "Ran
workloads on AWS EKS" breaks it, because EKS is also Kubernetes (Q10), so a
chunk retrieved for the cloud question would also be correct for Q10 and the
score stops meaning anything. `_validate()` enforces this mechanically by
rejecting any line that names another question's skill.
"""

from __future__ import annotations

import re
from collections import Counter

# A line as stored: (section, text). The section is the resume heading the line
# will be written under, which the resume builder in Part 2 needs in order to
# lay out a document that looks real.
Line = tuple[str, str]

# Every section name a line may claim. Positives are all "experience": evidence
# of having done the work belongs in employment history. Hard negatives get the
# other two, because "projects" and "certifications" are exactly where
# near-miss evidence lives on a real resume - a course attended, a tool
# evaluated.
SECTIONS: frozenset[str] = frozenset({"experience", "projects", "certifications"})

# The ten test questions, in the words a recruiter would use. These ids are
# referenced by the grader, so they must not be renumbered once scores exist.
QUESTIONS: dict[str, str] = {
    "Q01": "Who has built a CI/CD pipeline?",
    "Q02": "Who has written Kafka consumers?",
    "Q03": "Who has AWS deployment experience?",
    "Q04": "Who has tuned database performance?",
    "Q05": "Who has carried an on-call pager and handled incidents?",
    "Q06": "Who has shipped a public API?",
    "Q07": "Who has mentored junior engineers?",
    "Q08": "Who has written infrastructure as code?",
    "Q09": "Who has built vector or semantic search?",
    "Q10": "Who has run Kubernetes in production?",
}

# Two positives per question, 20 in total. Two rather than one so a search can
# be scored on ranking, not merely on finding the single right row.
POSITIVE: dict[str, list[Line]] = {
    "Q01": [
        ("experience", "Built the delivery pipeline in GitHub Actions from an empty repository"),
        ("experience", "Replaced nightly manual releases with an automated deploy on every merge"),
    ],
    "Q02": [
        ("experience", "Wrote Kafka consumers that processed 1.2 million events per day"),
        ("experience", "Fixed a consumer group rebalance bug that was duplicating every message"),
    ],
    "Q03": [
        ("experience", "Deployed and operated production services on AWS for three years"),
        ("experience", "Moved our image processing workload onto AWS Lambda and S3"),
    ],
    "Q04": [
        ("experience", "Cut p99 query latency from 400ms to 25ms by redesigning the index layout"),
        ("experience", "Tuned Postgres autovacuum and work_mem on a two-terabyte database"),
    ],
    "Q05": [
        ("experience", "Carried the primary on-call pager for a payments service for two years"),
        ("experience", "Ran incident response for a four-hour outage and wrote the postmortem"),
    ],
    "Q06": [
        ("experience", "Designed and shipped a public REST API used by 300 external customers"),
        ("experience", "Versioned and deprecated public endpoints with a written migration guide"),
    ],
    "Q07": [
        ("experience", "Mentored three junior engineers, two of whom were promoted within a year"),
        ("experience", "Ran the onboarding buddy programme for new graduate hires"),
    ],
    "Q08": [
        ("experience", "Wrote the Terraform modules for every staging and production network"),
        ("experience", "Moved hand-built cloud resources into Terraform state without downtime"),
    ],
    "Q09": [
        ("experience", "Built hybrid retrieval with pgvector cosine similarity and keyword rank"),
        ("experience", "Chose HNSW over IVFFlat after measuring recall on a held-out set"),
    ],
    "Q10": [
        ("experience", "Ran a 40-node Kubernetes cluster in production for two years"),
        ("experience", "Operated production Kubernetes workloads with pod disruption budgets"),
    ],
}

# Twelve hard negatives. Q02 and Q03 get two each, because their near misses are
# the most instructive: producing to Kafka is genuinely Kafka work and still the
# wrong half of it, and "AWS Certified Cloud Practitioner" is genuinely about
# AWS while proving nothing was ever deployed.
HARD_NEGATIVE: dict[str, list[Line]] = {
    "Q01": [
        ("experience", "Pushed branches and waited for the build to go green"),
    ],
    "Q02": [
        ("experience", "Published audit events to Kafka from a producer"),
        ("projects", "Compared Kafka against RabbitMQ in a written design document"),
    ],
    "Q03": [
        # The canonical hard negative: every word says AWS, none says deployed.
        ("certifications", "AWS Certified Cloud Practitioner"),
        ("experience", "Attended an internal AWS architecture review as a stakeholder"),
    ],
    "Q04": [
        ("experience", "Ran database migrations as part of every release"),
    ],
    "Q05": [
        ("experience", "Attended incident review meetings as an observer"),
    ],
    "Q06": [
        ("projects", "Consumed a third-party public API for currency conversion rates"),
    ],
    "Q07": [
        ("experience", "Was mentored by a principal engineer for six months"),
    ],
    "Q08": [
        ("projects", "Read Terraform configuration written by the platform team"),
    ],
    "Q09": [
        ("projects", "Read a paper on approximate nearest neighbour search"),
    ],
    "Q10": [
        ("experience", "Deployed to a Kubernetes cluster that another team operated"),
    ],
}

# Twenty work-shaped filler lines. These are the padding that actually matters:
# they sit under *experience*, shoulder to shoulder with the positives and the
# hard negatives, so finding the evidence means reading the lines rather than
# noticing which section they are in.
#
# Deliberately clear of every question's vocabulary - a filler line that
# mentioned Kafka would not be filler, it would be an unfiled hard negative
# quietly corrupting the scores - and clear of each question's *substance* too.
# "Trimmed the nightly report job from two hours to twenty minutes" is
# performance work on a batch job, not the database tuning Q04 asks for, which
# is the kind of near-miss a real resume is full of.
WORK_FILLER: list[str] = [
    "Reviewed teammates' pull requests most mornings",
    "Wrote unit and integration tests for the order service",
    "Fixed production bugs reported by the support team",
    "Took part in sprint planning and estimation every two weeks",
    "Wrote the internal design document for the billing rewrite",
    "Refactored a legacy module into smaller, testable units",
    "Paired with another engineer on a tricky date-handling defect",
    "Kept the service README and local setup notes up to date",
    "Moved the codebase from Java 11 to Java 17",
    "Removed dead code and unused dependencies from the repository",
    "Attended weekly backlog grooming with the product owner",
    "Wrote SQL reports for the finance team every month",
    "Added input validation to the customer signup form",
    "Replaced a third-party library with an in-house implementation",
    "Triaged and closed over 200 tickets in the issue tracker",
    "Presented a demo of the new reporting filters at a team showcase",
    "Standardised error messages across the internal services",
    "Wrote a command-line tool that generates test fixtures",
    "Trimmed the nightly report job from two hours to twenty minutes",
    "Updated the team coding standards after a retrospective",
]

# Six hobbies, of which each resume draws 2 to 4. Short on purpose: an
# Interests section long enough to pad a resume is not something a recruiter
# has ever seen, and padding belongs in WORK_FILLER where it does some work.
INTERESTS: list[str] = [
    "Enjoys long-distance running and completed a half marathon last year",
    "Plays chess competitively at club level",
    "Member of a local photography society",
    "Learning to play the classical guitar",
    "Enjoys cooking and hosting friends at the weekend",
    "Keen amateur cyclist and weekend hiker",
]

# The skill tag that belongs with each question, written into
# resume_chunks.skills. Hard negatives get the SAME tag as the positives they
# shadow, so a skills filter alone cannot separate them: "has Kafka" is true of
# both the consumer line and the producer line. Only the text can tell them
# apart, which stops the eval being passable by filtering.
SKILL_FOR_QUESTION: dict[str, str] = {
    "Q01": "CI/CD",
    "Q02": "Kafka",
    "Q03": "AWS",
    "Q04": "Postgres",
    "Q05": "On-call",
    "Q06": "REST",
    "Q07": "Mentoring",
    "Q08": "Terraform",
    "Q09": "pgvector",
    "Q10": "Kubernetes",
}

# Noise for the skills column. Every candidate gets some, so a skills filter
# never sees a resume whose only tags are the answer.
#
# Docker is deliberately absent: it sits close enough to Kubernetes that
# tagging a filler chunk with it would blur Q10, which is the skills-column
# version of the one-question rule.
GENERIC_SKILLS: list[str] = [
    "Java",
    "Python",
    "SQL",
    "Git",
    "Linux",
    "Bash",
    "Maven",
    "JUnit",
    "Agile",
    "Jira",
]


def all_lines() -> list[tuple[str | None, str, str]]:
    """Every line as (question_id, section, text). None means filler."""
    lines: list[tuple[str | None, str, str]] = []
    for mapping in (POSITIVE, HARD_NEGATIVE):
        for question_id, entries in mapping.items():
            lines.extend((question_id, section, text) for section, text in entries)
    lines.extend((None, "experience", text) for text in WORK_FILLER)
    lines.extend((None, "interests", text) for text in INTERESTS)
    return lines


def expected_texts(question_id: str) -> frozenset[str]:
    """The answer key for one question: exactly its positive lines.

    A frozenset because grading asks "is this retrieved chunk correct", which
    is a membership test, and because an immutable key cannot be edited by the
    code being graded.
    """
    return frozenset(text for _, text in POSITIVE[question_id])


def _mentions(text: str, skill: str) -> bool:
    """Whole-word, case-insensitive skill mention.

    Word boundaries, not `in`: a substring test would see "REST" inside
    "request" and "interest" and reject half the filler.
    """
    return re.search(rf"\b{re.escape(skill)}\b", text, re.IGNORECASE) is not None


def _validate() -> None:
    """Fail at import if the library is internally inconsistent.

    Deliberately at import rather than in a test. A broken library still
    produces a plausible-looking score, and a silently wrong score is worse
    than a crash. Same reasoning as putting the UNIQUE constraint in Postgres
    instead of in Python.
    """
    if sorted(QUESTIONS) != [f"Q{n:02d}" for n in range(1, 11)]:
        raise ValueError(f"expected Q01..Q10, got {sorted(QUESTIONS)}")

    for name, mapping in (("POSITIVE", POSITIVE), ("HARD_NEGATIVE", HARD_NEGATIVE)):
        if unknown := sorted(set(mapping) - set(QUESTIONS)):
            raise ValueError(f"{name} refers to unknown question ids: {unknown}")
        if missing := sorted(set(QUESTIONS) - set(mapping)):
            raise ValueError(f"{name} has no lines for: {missing}")
        for question_id, entries in mapping.items():
            for section, _ in entries:
                if section not in SECTIONS:
                    raise ValueError(f"{question_id}: unknown section {section!r}")

    for question_id, entries in POSITIVE.items():
        if len(entries) != 2:
            raise ValueError(f"{question_id}: expected 2 positives, got {len(entries)}")
        if any(section != "experience" for section, _ in entries):
            raise ValueError(f"{question_id}: positives must sit under 'experience'")

    for question_id, entries in HARD_NEGATIVE.items():
        if not 1 <= len(entries) <= 2:
            raise ValueError(f"{question_id}: expected 1-2 hard negatives, got {len(entries)}")

    negatives = sum(len(entries) for entries in HARD_NEGATIVE.values())
    if negatives != 12:
        raise ValueError(f"expected 12 hard negatives in total, got {negatives}")
    if len(WORK_FILLER) != 20:
        raise ValueError(f"expected 20 work filler lines, got {len(WORK_FILLER)}")
    if len(INTERESTS) != 6:
        raise ValueError(f"expected 6 interest lines, got {len(INTERESTS)}")

    texts = Counter(text for _, _, text in all_lines())
    if duplicates := sorted(text for text, n in texts.items() if n > 1):
        raise ValueError(f"duplicate line text, which would double-count: {duplicates}")

    if missing_skill := sorted(set(QUESTIONS) - set(SKILL_FOR_QUESTION)):
        raise ValueError(f"SKILL_FOR_QUESTION is missing: {missing_skill}")
    if overlap := sorted(set(GENERIC_SKILLS) & set(SKILL_FOR_QUESTION.values())):
        raise ValueError(f"GENERIC_SKILLS must not include an answer skill: {overlap}")

    # The one-question rule, enforced rather than trusted. This is the check
    # that would have caught "Ran workloads on AWS EKS".
    for question_id, section, text in all_lines():
        for other_id, skill in SKILL_FOR_QUESTION.items():
            if other_id == question_id or not _mentions(text, skill):
                continue
            owner = question_id or "FILLER"
            raise ValueError(
                f"{owner} line {text!r} (section {section}) names {other_id}'s skill "
                f"{skill!r}, so it answers two questions"
            )


_validate()


def main() -> None:
    """Print the library's shape. Run: uv run python -m eval.bullets"""
    negatives = sum(len(entries) for entries in HARD_NEGATIVE.values())
    print(f"questions      : {len(QUESTIONS)}")
    print(f"positives      : {sum(len(e) for e in POSITIVE.values())}")
    print(f"hard negatives : {negatives}")
    print(f"work filler    : {len(WORK_FILLER)}")
    print(f"interests      : {len(INTERESTS)}")
    print(f"total lines    : {len(all_lines())}")
    print(f"generic skills : {len(GENERIC_SKILLS)}")
    print()
    print(f"{'id':<5}{'pos':>4}{'neg':>4}  {'skill':<12}question")
    for question_id, question in QUESTIONS.items():
        print(
            f"{question_id:<5}{len(POSITIVE[question_id]):>4}"
            f"{len(HARD_NEGATIVE[question_id]):>4}  "
            f"{SKILL_FOR_QUESTION[question_id]:<12}{question}"
        )
    print()
    print("validation: passed (runs at import)")


if __name__ == "__main__":
    main()
