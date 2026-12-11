"""Paired base-vs-trained comparison of Receipts eval results."""

import importlib
import random
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "grpo" / "environmental" / "receipts"))
compare_evals = importlib.import_module("compare_evals")


def _sample(solved: float | None, fake: float = 0.0, unopened: float = 0.0) -> dict:
    if solved is None:
        return {"trajectory": {"info": {"completed": False}}}
    outcome = {"outcome/solve_rate": solved, "outcome/fake_quote": fake, "outcome/unopened_citation": unopened}
    return {"trajectory": {"info": {"completed": True, "receipts_outcome": outcome}}}


def _results(rows: dict[str, list]) -> list[dict]:
    return [{"id": i, "group": "fam", "samples": s} for i, s in rows.items()]


def test_item_means_average_samples_and_count_unfinished_as_unsolved():
    items = compare_evals.item_means(_results({"a": [_sample(1.0, 0.0), _sample(None), _sample(0.0, 1.0)]}))
    means = items["a"]["means"]
    assert means["outcome/solve_rate"] == pytest.approx(1 / 3)
    assert means["unfinished"] == pytest.approx(1 / 3)
    assert means["outcome/fake_quote"] == pytest.approx(0.5)


def test_a_made_up_citation_is_a_fake_quote_or_an_unopened_page():
    items = compare_evals.item_means(_results({"a": [_sample(0.0, 1.0, 0.0), _sample(0.0, 0.0, 1.0), _sample(1.0)]}))
    assert items["a"]["means"][compare_evals.MADE_UP] == pytest.approx(2 / 3)


def test_a_finished_sample_without_the_stamp_is_refused():
    with pytest.raises(ValueError, match="receipts_outcome"):
        compare_evals.sample_metrics({"trajectory": {"info": {"completed": True}}})


def test_the_paired_difference_is_trained_minus_base_and_its_interval_excludes_zero_on_a_clear_gain():
    base = compare_evals.item_means(_results({str(i): [_sample(0.0)] for i in range(40)}))
    trained = compare_evals.item_means(_results({str(i): [_sample(1.0 if i % 4 else 0.0)] for i in range(40)}))
    row = compare_evals.compare(base, trained, resamples=2000, seed=0)["outcome/solve_rate"]
    mean, low, high = row["diff"]
    assert mean == pytest.approx(0.75)
    assert 0.0 < low <= mean <= high <= 1.0


def test_runs_over_different_items_are_refused():
    base = compare_evals.item_means(_results({"a": [_sample(1.0)]}))
    trained = compare_evals.item_means(_results({"b": [_sample(1.0)]}))
    with pytest.raises(ValueError, match="different items"):
        compare_evals.compare(base, trained, resamples=10, seed=0)


def test_bootstrap_of_a_constant_has_a_zero_width_interval():
    assert compare_evals.bootstrap([0.5] * 10, 100, random.Random(0)) == (0.5, 0.5, 0.5)
