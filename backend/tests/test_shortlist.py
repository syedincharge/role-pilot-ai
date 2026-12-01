"""Shortlist unit tests: no network, no API key, no database.

The judge is driven through an httpx.MockTransport that answers each chunk
differently, so the fan-out, the grouping and the failure accounting are
tested without a live model. Async tests run through asyncio.run rather than
a plugin, matching test_health.py.
"""

import asyncio
import json

import httpx
import pytest

from app.retrieval.judge import JudgeError
from app.retrieval.search import RetrievedChunk
from app.retrieval.shortlist import Shortlist, build_shortlist, judge_all

QUESTION = "Who has used Kafka in production?"

# Four chunks across three candidates, in retrieval order: candidate 2 is
# nearest, and owns two of them.
CHUNKS = [
    RetrievedChunk(2, "Dana Okafor", 1, "experience", "Ran Kafka clusters in production", 0.11),
    RetrievedChunk(5, "Lee Brandt", 2, "projects", "Read the Kafka docs end to end", 0.19),
    RetrievedChunk(2, "Dana Okafor", 2, "projects", "Tuned Kafka consumer lag to zero", 0.23),
    RetrievedChunk(9, "Priya Raman", 1, "skills_detail", "Kafka, Spark, Flink", 0.31),
]


def transport(responder) -> httpx.MockTransport:
    """Dispatch on the chunk text, which the prompt embeds verbatim.

    `responder` maps a chunk's content to the JSON the model should return,
    or to an int status code to make that one call fail.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        prompt = json.loads(request.content)["messages"][-1]["content"]
        for chunk in CHUNKS:
            if chunk.content in prompt:
                outcome = responder(chunk)
                break
        else:  # pragma: no cover - a chunk we never registered
            raise AssertionError(f"unexpected prompt: {prompt}")
        if isinstance(outcome, int):
            return httpx.Response(outcome, json={"error": "upstream"})
        body = {"choices": [{"message": {"content": json.dumps(outcome)}}]}
        return httpx.Response(200, json=body)

    return httpx.MockTransport(handler)


def grounded(chunk: RetrievedChunk) -> dict:
    """A relevant verdict quoting the chunk, so the guard lets it through."""
    return {"relevant": True, "evidence": chunk.content, "reason": "did the work"}


def irrelevant(_: RetrievedChunk) -> dict:
    return {"relevant": False, "evidence": "", "reason": "only a mention"}


def run(responder) -> Shortlist:
    async def go() -> Shortlist:
        async with httpx.AsyncClient(transport=transport(responder)) as client:
            return await build_shortlist(client, QUESTION, CHUNKS)

    return asyncio.run(go())


# --- grouping --------------------------------------------------------------


def test_relevant_chunks_are_grouped_by_candidate() -> None:
    shortlist = run(grounded)

    assert [hits.candidate_id for hits in shortlist.candidates] == [2, 5, 9]
    dana = shortlist.candidates[0]
    assert dana.candidate_name == "Dana Okafor"
    assert [citation.quote for citation in dana.citations] == [
        "Ran Kafka clusters in production",
        "Tuned Kafka consumer lag to zero",
    ]
    assert [(c.page, c.section) for c in dana.citations] == [(1, "experience"), (2, "projects")]


def test_candidates_keep_retrieval_order() -> None:
    """Nearest chunk first means the strongest match is listed first.

    Candidate 2 owns the nearest chunk, so they lead even though candidate 5's
    only chunk is judged before candidate 2's second one.
    """
    shortlist = run(
        lambda chunk: grounded(chunk) if chunk.candidate_id in (2, 5) else irrelevant(chunk)
    )
    assert [hits.candidate_id for hits in shortlist.candidates] == [2, 5]


def test_a_candidate_with_no_surviving_chunk_is_absent() -> None:
    shortlist = run(lambda chunk: grounded(chunk) if chunk.candidate_id == 9 else irrelevant(chunk))

    assert [hits.candidate_id for hits in shortlist.candidates] == [9]
    assert shortlist.rejected == 3


def test_nobody_survives_is_an_empty_shortlist_not_an_error() -> None:
    shortlist = run(irrelevant)

    assert shortlist.candidates == []
    assert shortlist.rejected == 4
    assert shortlist.is_complete is True


def test_an_ungrounded_quote_is_dropped_by_the_judges_guard() -> None:
    """The guard runs inside judge(), so a made-up quote never reaches a citation."""
    shortlist = run(
        lambda chunk: {"relevant": True, "evidence": "Invented this entirely", "reason": "x"}
    )

    assert shortlist.candidates == []
    assert shortlist.rejected == 4


# --- failure accounting ----------------------------------------------------


def test_one_failed_call_does_not_lose_the_others() -> None:
    """The reason gather runs with return_exceptions=True."""
    shortlist = run(lambda chunk: 429 if chunk.candidate_id == 5 else grounded(chunk))

    assert [hits.candidate_id for hits in shortlist.candidates] == [2, 9]
    assert shortlist.failed == 1
    assert shortlist.judged == 4


def test_a_failed_chunk_is_not_counted_as_a_rejection() -> None:
    """'We could not check' and 'we checked, it is not evidence' are different."""
    shortlist = run(lambda chunk: 500 if chunk.candidate_id == 5 else grounded(chunk))

    assert shortlist.failed == 1
    assert shortlist.rejected == 0


def test_an_incomplete_shortlist_says_so() -> None:
    shortlist = run(lambda chunk: 503 if chunk.candidate_id == 2 else grounded(chunk))

    assert shortlist.is_complete is False
    assert shortlist.failed == 2
    assert [hits.candidate_id for hits in shortlist.candidates] == [5, 9]


def test_every_call_failing_still_returns_a_shortlist() -> None:
    shortlist = run(lambda _: 429)

    assert shortlist.candidates == []
    assert shortlist.failed == 4
    assert shortlist.is_complete is False


def test_judge_all_returns_the_error_in_place_not_raised() -> None:
    async def go() -> list:
        async with httpx.AsyncClient(
            transport=transport(lambda chunk: 429 if chunk.candidate_id == 5 else grounded(chunk))
        ) as client:
            return await judge_all(client, QUESTION, CHUNKS)

    results = asyncio.run(go())
    assert isinstance(results[1], JudgeError)
    assert [isinstance(r, JudgeError) for r in results] == [False, True, False, False]


def test_an_unexpected_exception_is_not_swallowed() -> None:
    """A bug must not be laundered into 'this candidate had no evidence'."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise MemoryError("not a JudgeError")

    async def go() -> Shortlist:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await build_shortlist(client, QUESTION, CHUNKS)

    with pytest.raises(MemoryError):
        asyncio.run(go())


# --- degenerate input ------------------------------------------------------


def test_no_chunks_means_no_calls_and_an_empty_shortlist() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("judge must not be called with no chunks")

    async def go() -> Shortlist:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await build_shortlist(client, QUESTION, [])

    shortlist = asyncio.run(go())
    assert shortlist == Shortlist(candidates=[], retrieved=[], judged=0, rejected=0, failed=0)


def test_retrieved_records_every_candidate_the_judge_saw() -> None:
    """Distinct, in retrieval order, including those whose evidence was rejected."""
    shortlist = run(lambda chunk: grounded(chunk) if chunk.candidate_id == 2 else irrelevant(chunk))

    assert shortlist.retrieved == [2, 5, 9]
    assert [hits.candidate_id for hits in shortlist.candidates] == [2]
