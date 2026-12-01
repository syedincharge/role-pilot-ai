"""analyze_jd tests: no network, no API key, no database.

The node is driven through an httpx.MockTransport, which is also the reason it
accepts a client: a node that built its own could only be tested by patching
httpx out from under it.
"""

import asyncio
import json

import httpx
import pytest

from backend.app.graph.nodes import (
    JD_PROMPT,
    MAX_REQUIREMENTS,
    MIN_REQUIREMENTS,
    JdAnalysisError,
    analyze_jd,
)

JD = "We need someone to own our deploy pipeline and our Postgres performance."
STATE = {"job_id": 809, "jd_text": JD}

# Already in the normalised form the node emits, so a test that is not ABOUT
# normalisation can compare against it directly.
THREE = ["built a ci/cd pipeline", "tuned database performance", "ran kubernetes in production"]


def reply(payload: object, status: int = 200) -> httpx.MockTransport:
    """Answer any request with one chat-completions body.

    Pass a string as `payload` to simulate a model that did not emit JSON.
    """
    content = payload if isinstance(payload, str) else json.dumps(payload)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"choices": [{"message": {"content": content}}]})

    return httpx.MockTransport(handler)


def run(transport: httpx.MockTransport, state: dict | None = None) -> dict[str, list[str]]:
    async def go() -> dict[str, list[str]]:
        async with httpx.AsyncClient(transport=transport) as client:
            return await analyze_jd(state or STATE, client)  # type: ignore[arg-type]

    return asyncio.run(go())


# --- the happy path --------------------------------------------------------


def test_returns_only_the_requirements_key() -> None:
    """A node returns a PARTIAL update; extra keys would overwrite other nodes' work."""
    update = run(reply({"requirements": THREE}))
    assert set(update) == {"requirements"}
    assert update["requirements"] == THREE


def test_the_job_description_reaches_the_prompt() -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps({"requirements": THREE})}}]},
        )

    run(httpx.MockTransport(handler))

    [body] = sent
    assert body["messages"][0]["content"] == JD_PROMPT
    assert JD in body["messages"][1]["content"]
    assert body["temperature"] == 0
    assert body["response_format"] == {"type": "json_object"}


def test_the_prompt_states_the_real_bounds() -> None:
    """The prompt shipped with `___` blanks once; this is why it cannot again."""
    assert "___" not in JD_PROMPT
    assert f"between {MIN_REQUIREMENTS} and {MAX_REQUIREMENTS}" in JD_PROMPT
    assert "DID" in JD_PROMPT


# --- normalisation, because these strings become evidence keys -------------


def test_requirements_are_lowercased_and_stripped() -> None:
    update = run(reply({"requirements": ["  AWS Deployment ", "Built A CI/CD Pipeline", "Kafka"]}))
    assert update["requirements"] == ["aws deployment", "built a ci/cd pipeline", "kafka"]


def test_duplicates_that_differ_only_in_case_or_spacing_collapse() -> None:
    """The collision that would split one person's quotes across two headings."""
    update = run(
        reply(
            {
                "requirements": [
                    "AWS deployment",
                    "aws deployment  ",
                    "AWS DEPLOYMENT",
                    "kafka",
                    "terraform",
                ]
            }
        )
    )
    assert update["requirements"] == ["aws deployment", "kafka", "terraform"]


def test_order_is_preserved_through_dedupe() -> None:
    update = run(reply({"requirements": ["c", "a", "c", "b"]}))
    assert update["requirements"] == ["c", "a", "b"]


def test_blank_entries_are_dropped_not_kept_as_empty_keys() -> None:
    update = run(reply({"requirements": ["kafka", "   ", "", "terraform", "aws"]}))
    assert update["requirements"] == ["kafka", "terraform", "aws"]


def test_non_string_entries_are_coerced_rather_than_crashing() -> None:
    update = run(reply({"requirements": ["kafka", 42, None, "aws"]}))
    assert update["requirements"] == ["kafka", "42", "none", "aws"]


# --- the 3-to-6 rule ------------------------------------------------------


def test_fewer_than_three_requirements_is_an_error() -> None:
    """Proceeding would rank people on one skill and look like a finished shortlist."""
    with pytest.raises(JdAnalysisError, match="need 3"):
        run(reply({"requirements": ["kafka", "aws"]}))


def test_an_empty_list_is_an_error() -> None:
    with pytest.raises(JdAnalysisError, match="Only 0 usable"):
        run(reply({"requirements": []}))


def test_duplicates_count_after_collapsing_not_before() -> None:
    """Four entries that are two requirements is still below the minimum."""
    with pytest.raises(JdAnalysisError, match="Only 2 usable"):
        run(reply({"requirements": ["kafka", "Kafka", "aws", "AWS "]}))


def test_more_than_six_is_capped_at_six() -> None:
    many = [f"requirement {index}" for index in range(10)]
    update = run(reply({"requirements": many}))

    assert len(update["requirements"]) == MAX_REQUIREMENTS
    assert update["requirements"] == many[:MAX_REQUIREMENTS]


def test_exactly_the_bounds_are_both_accepted() -> None:
    assert len(run(reply({"requirements": THREE}))["requirements"]) == MIN_REQUIREMENTS

    six = [f"requirement {index}" for index in range(MAX_REQUIREMENTS)]
    assert len(run(reply({"requirements": six}))["requirements"]) == MAX_REQUIREMENTS


# --- bad replies ----------------------------------------------------------


def test_a_string_instead_of_a_list_is_an_error_not_one_requirement_per_character() -> None:
    with pytest.raises(JdAnalysisError, match="must be a list, got str"):
        run(reply({"requirements": "built a CI/CD pipeline"}))


def test_a_missing_requirements_key_is_an_error() -> None:
    with pytest.raises(JdAnalysisError, match="must be a list, got NoneType"):
        run(reply({"summary": "looks like a devops role"}))


def test_a_json_array_at_the_top_level_is_an_error() -> None:
    with pytest.raises(JdAnalysisError, match="Expected a JSON object, got list"):
        run(reply(THREE))


def test_non_json_content_is_an_error() -> None:
    with pytest.raises(JdAnalysisError, match="Bad reply"):
        run(reply("Sure! Here are the requirements you asked for."))


def test_an_http_error_is_an_error() -> None:
    with pytest.raises(JdAnalysisError, match="HTTP 429"):
        run(reply({"requirements": THREE}, status=429))


# --- client ownership -----------------------------------------------------


def test_a_borrowed_client_is_left_open_for_the_next_node() -> None:
    """Closing the caller's client would break every node sharing the pool."""

    async def go() -> bool:
        async with httpx.AsyncClient(transport=reply({"requirements": THREE})) as client:
            await analyze_jd(STATE, client)  # type: ignore[arg-type]
            return client.is_closed

    assert asyncio.run(go()) is False


def test_the_state_is_not_mutated() -> None:
    state = {"job_id": 809, "jd_text": JD}
    run(reply({"requirements": THREE}), state)
    assert state == {"job_id": 809, "jd_text": JD}
