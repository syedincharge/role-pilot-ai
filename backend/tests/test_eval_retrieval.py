"""Scoring tests for the eval harness: pure functions, no DB and no network.

The harness is the thing that tells us whether retrieval is good, so its own
arithmetic needs to be right - a bug here is worse than a bug in retrieval,
because it hides one.
"""

import pytest

from scripts.eval_retrieval import check_labels_match_corpus, score


def test_perfect_shortlist_scores_one() -> None:
    recall, precision, ceiling = score({"a.pdf", "b.pdf"}, {"a.pdf", "b.pdf"}, {"a.pdf", "b.pdf"})
    assert (recall, precision, ceiling) == (1.0, 1.0, 1.0)


def test_half_the_relevant_people_found() -> None:
    recall, precision, _ = score({"a.pdf"}, {"a.pdf", "b.pdf"}, {"a.pdf", "b.pdf"})
    assert recall == 0.5
    assert precision == 1.0


def test_a_shortlist_padded_with_irrelevant_people_loses_precision() -> None:
    recall, precision, _ = score({"a.pdf", "junk.pdf"}, {"a.pdf", "junk.pdf"}, {"a.pdf"})
    assert recall == 1.0
    assert precision == 0.5


def test_an_empty_shortlist_scores_zero_precision_not_one() -> None:
    """Finding nobody is not perfect precision, however the formula reads."""
    recall, precision, _ = score(set(), {"a.pdf"}, {"a.pdf"})
    assert recall == 0.0
    assert precision == 0.0


def test_ceiling_is_one_when_retrieval_reached_everyone_relevant() -> None:
    everyone = {f"{i}.pdf" for i in range(5)}
    _, _, ceiling = score(set(), everyone, everyone)
    assert ceiling == 1.0


def test_ceiling_falls_when_retrieval_never_surfaced_some_relevant_people() -> None:
    """The k cap, measured: 15 people are relevant, retrieval reached 10 of them."""
    relevant = {f"{i}.pdf" for i in range(15)}
    reached = {f"{i}.pdf" for i in range(10)}

    _, _, ceiling = score(set(), reached, relevant)
    assert ceiling == pytest.approx(10 / 15)


def test_people_retrieval_reached_but_who_are_not_relevant_do_not_lift_the_ceiling() -> None:
    _, _, ceiling = score(set(), {"a.pdf", "filler.pdf", "trap.pdf"}, {"a.pdf", "b.pdf"})
    assert ceiling == 0.5


def test_recall_can_never_exceed_the_ceiling() -> None:
    """The invariant that makes the two numbers readable side by side."""
    reached = {"a.pdf", "b.pdf"}
    relevant = {"a.pdf", "b.pdf", "c.pdf"}

    recall, _, ceiling = score(reached, reached, relevant)
    assert recall == ceiling == pytest.approx(2 / 3)


def test_a_question_with_no_relevant_people_does_not_divide_by_zero() -> None:
    recall, _, ceiling = score(set(), set(), set())
    assert (recall, ceiling) == (1.0, 1.0)


# --- the answer key must describe the corpus we actually have ---------------


def test_labels_naming_an_unknown_file_is_fatal() -> None:
    labels = {"Q01": {"relevant": ["gone.pdf"], "hard_negatives": []}}

    with pytest.raises(SystemExit, match="gone.pdf"):
        check_labels_match_corpus(labels, {"here.pdf"})


def test_an_unknown_hard_negative_is_fatal_too() -> None:
    labels = {"Q01": {"relevant": ["here.pdf"], "hard_negatives": ["gone.pdf"]}}

    with pytest.raises(SystemExit, match="gone.pdf"):
        check_labels_match_corpus(labels, {"here.pdf"})


def test_labels_that_match_the_corpus_pass_silently() -> None:
    labels = {"Q01": {"relevant": ["a.pdf"], "hard_negatives": ["b.pdf"]}}

    check_labels_match_corpus(labels, {"a.pdf", "b.pdf", "c.pdf"})


def test_the_real_labels_file_matches_the_real_corpus_names() -> None:
    """Catches a renamed PDF before an eval run blames retrieval for it."""
    from scripts.eval_retrieval import load_labels

    labels = load_labels()
    named = {
        name
        for label in labels.values()
        for name in set(label["relevant"]) | set(label["hard_negatives"])
    }

    assert len(labels) == 10
    assert all(name.endswith(".pdf") for name in named)
    check_labels_match_corpus(labels, named)
