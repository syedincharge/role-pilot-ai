"""The one object every node in the graph reads and writes.

LangGraph is not a chain of function calls, and the difference matters for how
this file is written. A node does NOT receive the state and mutate it - it
receives a snapshot and RETURNS a partial dict of just the keys it changed,
which LangGraph merges in. So:

* The schema is split in two. `GraphInput` holds what the caller must supply,
  so invoking the graph without a `jd_text` is a type error. `RolePilotState`
  extends it with `total=False`, so every key a NODE writes is optional: a
  node that only writes `scores` returns `{"scores": ...}` and nothing else,
  and the keys no node has reached yet are genuinely absent rather than empty.
  `state.get("drafts")` being None and `state["drafts"] == {}` mean different
  things - not drafted yet versus drafted nobody - and a tool that emails
  people must not confuse them.

  `total=False` rather than wrapping each key in `NotRequired[...]`, because
  that would nest the reducer as `NotRequired[Annotated[dict, merge]]` and
  LangGraph reads reducers off the top level of a key's annotation. A reducer
  it fails to see does not raise - it silently falls back to last-write-wins,
  which is exactly the data loss the reducer was added to prevent.

* Keys that PARALLEL nodes write carry a reducer in `Annotated[...]`. Without
  one, LangGraph's default is last-write-wins: fan out one evidence node per
  requirement, and nine of the ten results are silently dropped. The reducer
  is the only thing that makes the fan-out safe, which is why `evidence`,
  `sent` and `judge_failures` have one and the sequential keys do not.

The flow these keys describe:

    analyse_jd    -> requirements          (one shortlist() question each)
    gather        -> evidence              (fans out, one node per requirement)
    score         -> scores
    draft         -> drafts                (top N only)
    [interrupt]   -> approval              (the recruiter, not the model)
    send          -> sent

Nothing between `draft` and `send` is automatic. `approval` is written by a
human through an `interrupt()`, and `send` reads `approval["selected_ids"]`
rather than `scores`, so an un-approved candidate cannot be emailed by a node
that merely forgot to check a flag.
"""

import operator
from typing import Annotated, Literal, TypedDict


def merge_evidence(
    left: dict[int, dict[str, list[str]]] | None,
    right: dict[int, dict[str, list[str]]] | None,
) -> dict[int, dict[str, list[str]]]:
    """Merge two evidence maps, two levels deep, without losing a quote.

    The reducer for a fan-out: ten requirement nodes each return evidence for
    the same candidates under their own requirement key, so a shallow
    `left | right` would keep only the last requirement per candidate. This
    merges per candidate AND per requirement.

    Quotes are de-duplicated but keep their order, because the same chunk can
    be retrieved for two requirements and a recruiter should not read the same
    sentence twice. Inputs are never mutated: LangGraph may replay a reducer
    when resuming from a checkpoint, and a reducer that edits its argument
    produces different answers on the replay.
    """
    merged: dict[int, dict[str, list[str]]] = {
        candidate_id: {requirement: list(quotes) for requirement, quotes in by_requirement.items()}
        for candidate_id, by_requirement in (left or {}).items()
    }
    for candidate_id, by_requirement in (right or {}).items():
        target = merged.setdefault(candidate_id, {})
        for requirement, quotes in by_requirement.items():
            existing = target.setdefault(requirement, [])
            existing.extend(quote for quote in quotes if quote not in existing)
    return merged


class Draft(TypedDict):
    """What the writer node produces for one candidate. Never sent unreviewed."""

    questions: list[str]
    email: str


class Approval(TypedDict):
    """The recruiter's decision, written by a human through `interrupt()`.

    `selected_ids` is the authority on who gets contacted - deliberately a
    separate list rather than a flag on `scores`, so approving a shortlist is
    an explicit act of naming people and cannot be inferred from a score.
    """

    status: Literal["approved", "rejected"]
    selected_ids: list[int]
    notes: str


class GraphInput(TypedDict):
    """What the caller must provide to start a run.

    Also the graph's declared input schema, so `invoke({"job_id": 1})` fails
    at the boundary instead of three nodes later on a missing `jd_text`.
    """

    job_id: int
    jd_text: str


class RolePilotState(GraphInput, total=False):
    """Job description in, approved outreach out.

    `total=False` applies to the keys declared HERE; `job_id` and `jd_text`
    stay required because they are inherited from `GraphInput`, which is
    total. Mixed totality across a TypedDict hierarchy is deliberate and
    supported - it is what lets one schema be both the input contract and the
    working state.
    """

    # --- written by one node each, in sequence ----------------------------
    requirements: list[str]
    """Each one becomes a question for `app.retrieval.pipeline.shortlist`, and
    each one is a KEY in `evidence`. 3 to 6 of them.

    The analyst node owns two guarantees, because `evidence` cannot recover
    from either being broken:

    * **Normalised and deduplicated**, order preserved. Two JD lines that
      analyse to the same requirement would otherwise be two keys that look
      identical to a recruiter, or one key whose quotes came from two
      different fan-out branches racing.
    * **Stable strings, never positions.** Keying evidence by index would make
      `2` mean a different requirement the moment the analyst returns them in
      another order, and the quotes would attach to the wrong requirement
      silently - a worse failure than a collision, because nothing about the
      output looks wrong. Strings also read straight out to the recruiter:
      `"aws deployment": [quote]`, not `2: [quote]`.
    """

    scores: dict[int, float]
    """candidate_id -> share of requirements met. Sort when reading, not here:
    a dict keyed by id is what every other node needs to look a candidate up,
    and a ranked list is a view of it."""

    drafts: dict[int, Draft]
    approval: Approval

    # --- written concurrently, so each needs a reducer --------------------
    evidence: Annotated[dict[int, dict[str, list[str]]], merge_evidence]
    """candidate_id -> requirement -> the quotes that survived the judge."""

    sent: Annotated[list[int], operator.add]
    """Candidate ids that were emailed.

    `operator.add` CONCATENATES, it does not deduplicate - and that is the
    honest shape, because this list cannot protect anyone on its own. If the
    graph crashes after an email leaves but before the checkpoint commits,
    resuming replays the send node against a state that never recorded it,
    and the candidate gets a second email.

    So the send node must check whether this candidate has already been
    contacted BEFORE it sends, against something durable that the crash could
    not have rolled back - not against `sent`, which is exactly the value that
    goes missing in the failure being guarded. At-least-once delivery is what
    a replayed graph gives you; the node is what makes it look at-most-once.
    """

    judge_failures: Annotated[int, operator.add]
    """Judge calls that errored, summed across every requirement.

    Carried in the state rather than logged because a candidate missing from
    `evidence` because the model was rate-limited looks exactly like one who
    had no evidence. The graph has to be able to tell a recruiter that the
    shortlist is incomplete - the same reason the eval exits non-zero on it.
    """
