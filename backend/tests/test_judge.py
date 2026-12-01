"""Judge unit tests: no network, no API key, no database.

Every call goes through an httpx.MockTransport, so the only thing under test is
our own parsing and the hallucination guard. Async tests run through
asyncio.run rather than a plugin, matching test_health.py - the project has no
pytest-asyncio.
"""

import asyncio
import json

import httpx
import pytest

from app.retrieval.judge import (
    QUOTE_NOT_FOUND,
    JudgeError,
    Verdict,
    judge,
    quote_is_grounded,
)

CHUNK = (
    "Senior Platform Engineer, Northwind Ltd (2021-2024)\n"
    "Migrated the billing service to Kubernetes and cut deploy time\n"
    "from 40 minutes to 6."
)
QUESTION = "Has this person run Kubernetes in production?"


def reply(payload: dict | str, status: int = 200) -> httpx.MockTransport:
    """A transport that answers every request with one chat-completions body.

    `payload` is the JSON the model is pretending to emit; pass a raw string to
    simulate a model that did not emit JSON at all.
    """
    content = payload if isinstance(payload, str) else json.dumps(payload)
    body = {"choices": [{"message": {"content": content}}]}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=body)

    return httpx.MockTransport(handler)


def ask(transport: httpx.MockTransport, chunk: str = CHUNK) -> Verdict:
    async def go() -> Verdict:
        async with httpx.AsyncClient(transport=transport) as client:
            return await judge(client, QUESTION, chunk)

    return asyncio.run(go())


# --- quote_is_grounded: the guard on its own -------------------------------


def test_exact_quote_is_grounded() -> None:
    assert quote_is_grounded(CHUNK, "Migrated the billing service to Kubernetes")


def test_quote_across_a_line_break_is_grounded() -> None:
    """The resume wraps mid-sentence; the model un-wraps it. Still the same words."""
    assert quote_is_grounded(CHUNK, "cut deploy time from 40 minutes to 6")


def test_quote_is_matched_case_insensitively() -> None:
    assert quote_is_grounded(CHUNK, "MIGRATED THE BILLING SERVICE")


def test_surrounding_quote_marks_and_ellipses_are_ignored() -> None:
    assert quote_is_grounded(CHUNK, '"Migrated the billing service..."')


def test_invented_quote_is_not_grounded() -> None:
    assert not quote_is_grounded(CHUNK, "Led the Kubernetes platform team for six years")


def test_paraphrase_is_not_grounded() -> None:
    """Same claim, different words - exactly what the guard exists to catch."""
    assert not quote_is_grounded(CHUNK, "moved billing onto Kubernetes")


@pytest.mark.parametrize("evidence", ["", "   ", '""', "..."])
def test_an_empty_quote_is_never_grounded(evidence: str) -> None:
    """'' is a substring of every chunk, so it must be rejected explicitly."""
    assert not quote_is_grounded(CHUNK, evidence)


# --- judge: the guard applied to a model reply -----------------------------


def test_relevant_with_a_real_quote_is_kept() -> None:
    verdict = ask(
        reply(
            {
                "relevant": True,
                "evidence": "Migrated the billing service to Kubernetes",
                "reason": "ran it in production",
            }
        )
    )
    assert verdict.relevant is True
    assert verdict.evidence == "Migrated the billing service to Kubernetes"
    assert verdict.reason == "ran it in production"


def test_relevant_with_an_invented_quote_is_demoted() -> None:
    verdict = ask(
        reply(
            {
                "relevant": True,
                "evidence": "Certified Kubernetes Administrator since 2019",
                "reason": "looks convincing",
            }
        )
    )
    assert verdict == Verdict(False, "", QUOTE_NOT_FOUND)


def test_relevant_with_no_quote_is_demoted() -> None:
    verdict = ask(reply({"relevant": True, "evidence": "", "reason": "trust me"}))
    assert verdict == Verdict(False, "", QUOTE_NOT_FOUND)


def test_an_irrelevant_verdict_is_passed_through_untouched() -> None:
    """The guard only fires on relevant=True: an unquoted 'no' is a fine answer."""
    verdict = ask(reply({"relevant": False, "evidence": "", "reason": "only a skills list"}))
    assert verdict == Verdict(False, "", "only a skills list")


def test_missing_fields_default_rather_than_crash() -> None:
    verdict = ask(reply({}))
    assert verdict == Verdict(False, "", "")


# --- judge: failure modes --------------------------------------------------


def test_http_error_raises_judge_error() -> None:
    with pytest.raises(JudgeError, match="HTTP 429"):
        ask(reply({"relevant": False}, status=429))


def test_non_json_reply_raises_judge_error() -> None:
    with pytest.raises(JudgeError, match="Bad reply"):
        ask(reply("Sure! The candidate definitely knows Kubernetes."))
