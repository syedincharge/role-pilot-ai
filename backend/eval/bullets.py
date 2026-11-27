"""The line library: every sentence a fake resume can be built from.

Java comparison: a fixture or seed class, but the fixtures carry their own
expected answers, so the grader needs no separate answer key.

Why a fixed library rather than generated or real resumes:

- **We know the right answer.** Each line is tagged with the question it
  answers, so "did the search find the right chunk" is a lookup, not a
  judgement call. Nothing here is graded by an LLM.
- **It is reproducible.** The same lines build the same resumes and produce the
  same scores, so a fall in recall means retrieval changed, not that the test
  data drifted.
- **No real PII.** Grading a matching engine on real resumes means keeping real
  people's data in a fixture. Every line below is invented.

Three kinds of line:

- `positive` - real evidence. It SHOULD be retrieved for its question.
- `hard_negative` - looks related, must NOT count. It shares the question's
  vocabulary while failing its substance: "Published audit events to Kafka from
  a producer" is Kafka work, but it is not consumer work.
- `filler` - neutral padding so a resume reads like a resume. Tagged to no
  question; retrieving it is a miss.

The hard negatives are the point of the whole file. A pure keyword search
scores well on positives alone, because the question's own words are sitting
right there in the text. Only the hard negatives separate a search that
understands the question from one that matches strings - which is exactly what
the hybrid of `resume_chunks.tsv` and `resume_chunks.embedding` is for.

`skills` mirrors `resume_chunks.skills`, and hard negatives deliberately carry
the same tags as the positives they shadow. A skills filter alone must not be
able to tell them apart: "has Kafka" is true of both the consumer line and the
producer line. Only the text can separate those two.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Literal

Kind = Literal["positive", "hard_negative", "filler"]

# The test questions, in the words a recruiter would use. The id is what every
# line is tagged with, so these ids are referenced by the grader and must not be
# renumbered once scores exist.
QUESTIONS: dict[str, str] = {
    "Q01": "Who has run Kubernetes in production?",
    "Q02": "Who has written Kafka consumers?",
    "Q03": "Who has led a team of engineers?",
    "Q04": "Who has built a CI/CD pipeline?",
    "Q05": "Who has tuned database performance?",
    "Q06": "Who has carried an on-call pager and handled incidents?",
    "Q07": "Who has shipped a public API?",
    "Q08": "Who has mentored junior engineers?",
    "Q09": "Who has written infrastructure as code?",
    "Q10": "Who has built vector or hybrid search?",
}


@dataclass(frozen=True, slots=True)
class Bullet:
    """One resume line and the truth about it.

    frozen: the library is shared module state that every test reads. If a test
    could mutate a line, test order would change the scores.
    """

    text: str
    kind: Kind
    # None for filler, a QUESTIONS key otherwise. Filler answers nothing, so
    # there is no honest value to put here - hence None, not "" or "Q00".
    question_id: str | None
    skills: tuple[str, ...] = ()


def _pos(question_id: str, text: str, *skills: str) -> Bullet:
    return Bullet(text=text, kind="positive", question_id=question_id, skills=skills)


def _neg(question_id: str, text: str, *skills: str) -> Bullet:
    return Bullet(text=text, kind="hard_negative", question_id=question_id, skills=skills)


def _fill(text: str) -> Bullet:
    return Bullet(text=text, kind="filler", question_id=None)


# Two positives and two hard negatives per question. Two positives so a search
# can be scored on ranking, not only on finding the single right row.
BULLETS: tuple[Bullet, ...] = (
    # Q01 - Kubernetes in production. Both negatives know the word, neither ran it.
    _pos("Q01", "Ran a 40-node Kubernetes cluster in production for two years", "Kubernetes"),
    _pos(
        "Q01",
        "Operated production Kubernetes workloads with pod disruption budgets",
        "Kubernetes",
    ),
    _neg("Q01", "Completed a Kubernetes certification course in the evenings", "Kubernetes"),
    _neg(
        "Q01",
        "Deployed to a Kubernetes cluster that the platform team operated for us",
        "Kubernetes",
    ),
    # Q02 - Kafka consumers. Producing to Kafka is Kafka work, and the wrong half of it.
    _pos("Q02", "Wrote Kafka consumers that processed 1.2M events per day", "Kafka"),
    _pos("Q02", "Fixed a consumer group rebalance bug that was duplicating processing", "Kafka"),
    _neg("Q02", "Published audit events to Kafka from a producer", "Kafka"),
    _neg("Q02", "Compared Kafka against RabbitMQ in a design document", "Kafka"),
    # Q03 - led a team. "Led" is the trap word: one negative was led, the other led
    # something that is not a team of engineers.
    _pos("Q03", "Led a team of five engineers through a payments rewrite", "Leadership"),
    _pos("Q03", "Acted as tech lead for the search squad, including hiring", "Leadership"),
    _neg("Q03", "Worked in a team of five led by a staff engineer"),
    _neg("Q03", "Led the weekly book club for the engineering organisation"),
    # Q04 - built CI/CD. Using a pipeline somebody else built does not count.
    _pos("Q04", "Built the CI/CD pipeline in GitHub Actions from scratch", "CI/CD"),
    _pos("Q04", "Introduced trunk-based deploys with automated canary rollout", "CI/CD"),
    _neg("Q04", "Pushed branches and waited for the CI pipeline to go green", "CI/CD"),
    _neg("Q04", "Filed tickets whenever the CI/CD pipeline broke", "CI/CD"),
    # Q05 - database performance. Both negatives are ordinary database work with no tuning.
    _pos(
        "Q05",
        "Cut p99 query latency from 400ms to 25ms by rewriting the index strategy",
        "Postgres",
    ),
    _pos("Q05", "Tuned Postgres autovacuum and work_mem on a 2TB database", "Postgres"),
    _neg("Q05", "Ran Alembic database migrations as part of every release", "Postgres"),
    _neg("Q05", "Wrote SQL queries against a read replica for weekly reports", "SQL"),
    # Q06 - on-call. Watching an incident is not handling one.
    _pos("Q06", "Carried the primary on-call pager for a payments service", "On-call"),
    _pos("Q06", "Led incident response for a four-hour outage and wrote the postmortem", "On-call"),
    _neg("Q06", "Attended incident review meetings as an observer"),
    _neg("Q06", "Read the on-call runbooks during onboarding", "On-call"),
    # Q07 - shipped a public API. Consuming one, or shipping an internal one, is not it.
    _pos("Q07", "Designed and shipped a public REST API used by 300 external customers", "REST"),
    _pos("Q07", "Versioned and deprecated public API endpoints with a migration guide", "REST"),
    _neg("Q07", "Consumed a third-party public API for currency conversion rates", "REST"),
    _neg("Q07", "Documented an internal API for two neighbouring teams", "REST"),
    # Q08 - mentored juniors. Being mentored is the mirror image.
    _pos(
        "Q08",
        "Mentored three junior engineers, two of whom were promoted within a year",
        "Mentoring",
    ),
    _pos("Q08", "Ran the onboarding buddy programme for new graduate hires", "Mentoring"),
    _neg("Q08", "Was mentored by a principal engineer for six months"),
    _neg("Q08", "Attended a mentoring skills workshop", "Mentoring"),
    # Q09 - wrote IaC. Reading it, or asking for it, is not writing it.
    _pos("Q09", "Wrote the Terraform modules for all staging and production VPCs", "Terraform"),
    _pos("Q09", "Migrated hand-built AWS resources into Terraform state", "Terraform", "AWS"),
    _neg("Q09", "Read Terraform configuration written by the platform team", "Terraform"),
    _neg("Q09", "Opened tickets asking the platform team to change our Terraform", "Terraform"),
    # Q10 - built vector search. Buying it or reading about it is not building it.
    _pos(
        "Q10",
        "Built hybrid retrieval combining pgvector cosine search with tsvector ranking",
        "pgvector",
    ),
    _pos("Q10", "Tuned HNSW index parameters to trade recall against query latency", "pgvector"),
    _neg("Q10", "Integrated a vendor search product through its SDK"),
    _neg("Q10", "Read a paper on approximate nearest neighbour search"),
    # Filler. Plausible resume furniture that answers nothing. Deliberately kept
    # clear of any vocabulary from the questions above - a filler line that
    # mentioned Kafka would not be filler, it would be an untagged hard negative.
    _fill("Graduated with a BSc in Computer Science"),
    _fill("Fluent in English and Urdu"),
    _fill("Available to start within four weeks"),
    _fill("Enjoys long-distance running and chess"),
    _fill("Holds a full driving licence"),
    _fill("Volunteered at a weekend coding club for teenagers"),
    _fill("References available on request"),
    _fill("Based in Dallas, Texas, open to hybrid work"),
    _fill("Attended three industry conferences last year"),
    _fill("Won a prize at an internal hackathon in 2023"),
    _fill("Completed an internal communication skills course"),
    _fill("Writes a small personal blog about productivity"),
)


def positives(question_id: str) -> tuple[Bullet, ...]:
    """Lines that SHOULD be retrieved for `question_id`."""
    return tuple(b for b in BULLETS if b.question_id == question_id and b.kind == "positive")


def hard_negatives(question_id: str) -> tuple[Bullet, ...]:
    """Lines that must NOT be counted as evidence for `question_id`."""
    return tuple(b for b in BULLETS if b.question_id == question_id and b.kind == "hard_negative")


def filler() -> tuple[Bullet, ...]:
    """Neutral lines. Retrieving one of these for any question is a miss."""
    return tuple(b for b in BULLETS if b.kind == "filler")


def by_kind(kind: Kind) -> tuple[Bullet, ...]:
    """Every line of one kind, across all questions."""
    return tuple(b for b in BULLETS if b.kind == kind)


def expected_texts(question_id: str) -> frozenset[str]:
    """The answer key for one question: exactly its positive lines.

    A frozenset because the grader asks "is this retrieved chunk correct",
    which is a membership test, and because an immutable key cannot be edited
    by the code being graded.
    """
    return frozenset(b.text for b in positives(question_id))


def _validate() -> None:
    """Fail at import if the library is internally inconsistent.

    Deliberately at import rather than in a test. A broken library would
    otherwise produce a plausible-looking score, and a silently wrong score is
    worse than a crash. Same reasoning as putting the UNIQUE constraint in
    Postgres instead of in Python.
    """
    counts = Counter(b.text for b in BULLETS)
    if duplicates := sorted(text for text, n in counts.items() if n > 1):
        raise ValueError(f"duplicate bullet text, which would double-count: {duplicates}")

    for bullet in BULLETS:
        if bullet.kind == "filler":
            if bullet.question_id is not None:
                raise ValueError(f"filler must answer no question: {bullet.text!r}")
        elif bullet.question_id not in QUESTIONS:
            raise ValueError(f"unknown question id {bullet.question_id!r}: {bullet.text!r}")

    for question_id in QUESTIONS:
        if not positives(question_id):
            raise ValueError(f"{question_id} has no positive line, so it cannot be scored")
        if not hard_negatives(question_id):
            raise ValueError(f"{question_id} has no hard negative, so it only tests keywords")


_validate()


def main() -> None:
    """Print the library's shape. Run: uv run python -m eval.bullets"""
    print(f"questions : {len(QUESTIONS)}")
    print(f"lines     : {len(BULLETS)}")
    for kind in ("positive", "hard_negative", "filler"):
        print(f"  {kind:<14}{len(by_kind(kind)):>3}")
    print()
    print(f"{'id':<5}{'pos':>4}{'neg':>4}  question")
    for question_id, question in QUESTIONS.items():
        print(
            f"{question_id:<5}{len(positives(question_id)):>4}"
            f"{len(hard_negatives(question_id)):>4}  {question}"
        )
    print()
    print("validation: passed (runs at import)")


if __name__ == "__main__":
    main()
