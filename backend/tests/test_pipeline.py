"""Pipeline tests: the seam, driven with a stub session and a fake embedder.

No database and no network. `retrieve` only needs an object with an awaitable
`execute` that yields rows, so a stub stands in for AsyncSession and the test
can assert the shape the eval harness will consume.
"""

import asyncio
import json
from dataclasses import dataclass

import httpx
import pytest

from app.ingest.embeddings import FakeEmbedder
from app.retrieval.pipeline import judged_shortlist, shortlist

QUESTION = "Who has used Kafka in production?"


@dataclass(frozen=True)
class Row:
    """One resume_chunks row, as SQLAlchemy would hand it back."""

    candidate_id: int
    candidate_name: str
    page: int
    section: str
    content: str
    distance: float


ROWS = [
    Row(2, "Dana Okafor", 1, "experience", "Ran Kafka clusters in production", 0.11),
    Row(5, "Lee Brandt", 2, "projects", "Read the Kafka docs end to end", 0.19),
    Row(2, "Dana Okafor", 2, "projects", "Tuned Kafka consumer lag to zero", 0.23),
]


class StubSession:
    """Answers one query with ROWS and records the parameters it was given."""

    def __init__(self, rows: list[Row] = ROWS) -> None:
        self.rows = rows
        self.params: dict | None = None

    async def execute(self, sql: object, params: dict) -> list[Row]:
        self.params = params
        return self.rows


def transport(responder) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        prompt = json.loads(request.content)["messages"][-1]["content"]
        row = next(r for r in ROWS if r.content in prompt)
        outcome = responder(row)
        if isinstance(outcome, int):
            return httpx.Response(outcome, json={"error": "upstream"})
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(outcome)}}]}
        )

    return httpx.MockTransport(handler)


def grounded(row: Row) -> dict:
    return {"relevant": True, "evidence": row.content, "reason": "did the work"}


def run(responder, *, session: StubSession | None = None, k: int = 20):
    session = session or StubSession()

    async def go():
        async with httpx.AsyncClient(transport=transport(responder)) as client:
            return await shortlist(
                session,  # type: ignore[arg-type]
                client,
                FakeEmbedder(),
                job_id=809,
                question=QUESTION,
                k=k,
            )

    return asyncio.run(go())


def test_returns_candidate_ids_mapped_to_evidence_lines() -> None:
    evidence, failed = run(grounded)

    assert failed == 0
    assert evidence == {
        2: [
            "p1 experience: Ran Kafka clusters in production",
            "p2 projects: Tuned Kafka consumer lag to zero",
        ],
        5: ["p2 projects: Read the Kafka docs end to end"],
    }


def test_candidates_keep_retrieval_order() -> None:
    evidence, _ = run(grounded)
    assert list(evidence) == [2, 5]


def test_mapping_is_a_plain_dict_so_an_unknown_candidate_raises() -> None:
    """Not a defaultdict: `[]` for an unseen id would read as 'considered, no evidence'."""
    evidence, _ = run(grounded)

    assert type(evidence) is dict
    with pytest.raises(KeyError):
        evidence[12345]


def test_failed_judge_calls_are_counted_and_reported() -> None:
    evidence, failed = run(lambda row: 429 if row.candidate_id == 5 else grounded(row))

    assert failed == 1
    assert list(evidence) == [2]


def test_the_job_id_and_k_reach_the_query() -> None:
    """Guards the bug where :job_id was bound but never used in the SQL."""
    session = StubSession()
    run(grounded, session=session, k=7)

    assert session.params is not None
    assert session.params["job_id"] == 809
    assert session.params["k"] == 7


def test_the_query_vector_is_the_embedded_question() -> None:
    session = StubSession()
    run(grounded, session=session)

    [expected] = asyncio.run(FakeEmbedder().embed([QUESTION]))
    assert session.params is not None
    assert session.params["q"] == str(expected)


def test_no_chunks_means_an_empty_mapping_not_an_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("judge must not be called with no chunks")

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await shortlist(
                StubSession(rows=[]),  # type: ignore[arg-type]
                client,
                FakeEmbedder(),
                job_id=809,
                question=QUESTION,
            )

    evidence, failed = asyncio.run(go())
    assert evidence == {}
    assert failed == 0


def test_both_shapes_come_from_one_run() -> None:
    """judged_shortlist keeps the names and counts the flat shape drops."""

    async def go():
        async with httpx.AsyncClient(transport=transport(grounded)) as client:
            return await judged_shortlist(
                StubSession(),  # type: ignore[arg-type]
                client,
                FakeEmbedder(),
                job_id=809,
                question=QUESTION,
            )

    judged = asyncio.run(go())
    assert judged.judged == 3
    assert judged.rejected == 0
    assert judged.is_complete is True
    assert [hits.candidate_name for hits in judged.candidates] == ["Dana Okafor", "Lee Brandt"]
