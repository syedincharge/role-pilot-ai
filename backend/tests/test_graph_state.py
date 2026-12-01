"""State schema tests: the reducers, and the shape LangGraph reads off the keys.

No graph is built here and LangGraph is not imported - these test the parts
that are plain Python, because a reducer bug does not raise. LangGraph just
keeps the wrong value, and the run completes looking fine with nine tenths of
the evidence missing.
"""

import operator
from typing import get_type_hints

from app.graph.state import GraphInput, RolePilotState, merge_evidence

# --- merge_evidence: the fan-out reducer ------------------------------------


def test_two_requirements_for_one_candidate_are_both_kept() -> None:
    """The bug a shallow `left | right` would cause: one requirement survives."""
    left = {7: {"kubernetes": ["Ran three clusters"]}}
    right = {7: {"kafka": ["Wrote consumers"]}}

    assert merge_evidence(left, right) == {
        7: {"kubernetes": ["Ran three clusters"], "kafka": ["Wrote consumers"]}
    }


def test_two_candidates_are_both_kept() -> None:
    merged = merge_evidence({7: {"kafka": ["a"]}}, {9: {"kafka": ["b"]}})
    assert merged == {7: {"kafka": ["a"]}, 9: {"kafka": ["b"]}}


def test_quotes_for_the_same_requirement_accumulate() -> None:
    merged = merge_evidence({7: {"kafka": ["a"]}}, {7: {"kafka": ["b"]}})
    assert merged == {7: {"kafka": ["a", "b"]}}


def test_a_repeated_quote_is_not_duplicated() -> None:
    """One chunk can be retrieved for two requirements; nobody reads it twice."""
    merged = merge_evidence({7: {"kafka": ["a", "b"]}}, {7: {"kafka": ["b", "c"]}})
    assert merged == {7: {"kafka": ["a", "b", "c"]}}


def test_quote_order_is_preserved() -> None:
    """Retrieval order is relevance order, so dedup must not reshuffle."""
    merged = merge_evidence({7: {"kafka": ["first", "second"]}}, {7: {"kafka": ["third"]}})
    assert merged[7]["kafka"] == ["first", "second", "third"]


def test_neither_argument_is_mutated() -> None:
    """LangGraph replays reducers when resuming from a checkpoint.

    A reducer that edits its inputs gives a different answer on the replay,
    so the run that resumes is not the run that was interrupted.
    """
    left = {7: {"kafka": ["a"]}}
    right = {7: {"kafka": ["b"]}}

    merge_evidence(left, right)

    assert left == {7: {"kafka": ["a"]}}
    assert right == {7: {"kafka": ["b"]}}


def test_the_reducer_is_idempotent_on_a_replayed_update() -> None:
    """Applying the same update twice must not double the quotes."""
    once = merge_evidence({7: {"kafka": ["a"]}}, {7: {"kafka": ["b"]}})
    twice = merge_evidence(once, {7: {"kafka": ["b"]}})

    assert once == twice


def test_an_absent_state_key_merges_as_empty() -> None:
    """The first node to write evidence reduces against None, not {}."""
    assert merge_evidence(None, {7: {"kafka": ["a"]}}) == {7: {"kafka": ["a"]}}
    assert merge_evidence({7: {"kafka": ["a"]}}, None) == {7: {"kafka": ["a"]}}
    assert merge_evidence(None, None) == {}


def test_a_candidate_with_no_evidence_for_a_requirement_is_still_recorded() -> None:
    """An empty quote list is a real answer: judged, nothing survived."""
    merged = merge_evidence({7: {"kafka": ["a"]}}, {7: {"terraform": []}})
    assert merged == {7: {"kafka": ["a"], "terraform": []}}


# --- the schema LangGraph introspects --------------------------------------


def test_the_input_contract_is_required_and_the_rest_is_not() -> None:
    """A node writes a partial dict, so its keys must be optional."""
    assert RolePilotState.__required_keys__ == frozenset({"job_id", "jd_text"})
    assert "scores" in RolePilotState.__optional_keys__
    assert "evidence" in RolePilotState.__optional_keys__


def test_graph_input_holds_only_what_a_caller_supplies() -> None:
    assert set(GraphInput.__annotations__) == {"job_id", "jd_text"}


def test_every_concurrently_written_key_carries_its_reducer() -> None:
    """The regression guard that matters most in this file.

    A reducer LangGraph cannot see does not raise - it falls back to
    last-write-wins, and the fan-out silently keeps one result in ten. This
    asserts the reducer is reachable the way LangGraph reaches it, off the top
    level of the annotation, so wrapping a key in NotRequired[...] again
    breaks a test instead of breaking a run.
    """
    hints = get_type_hints(RolePilotState, include_extras=True)

    assert hints["evidence"].__metadata__ == (merge_evidence,)
    assert hints["sent"].__metadata__ == (operator.add,)
    assert hints["judge_failures"].__metadata__ == (operator.add,)


def test_sequentially_written_keys_have_no_reducer() -> None:
    """Last-write-wins is correct for these; a reducer would be noise."""
    hints = get_type_hints(RolePilotState, include_extras=True)

    for key in ("requirements", "scores", "drafts", "approval"):
        assert not hasattr(hints[key], "__metadata__"), f"{key} gained an unexpected reducer"


def test_the_sent_reducer_concatenates_and_does_not_deduplicate() -> None:
    """Why the send node needs its own guard, not a trust in `sent`.

    A replay after a crash re-runs send against a state that never recorded
    the first email. `operator.add` will happily hold the same id twice, so
    nothing in the state layer prevents a second email - only a check inside
    the node does.
    """
    assert operator.add([7], [7]) == [7, 7]
