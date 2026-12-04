"""Receipts dataset builder: eval items never reach train, the test sample is seeded, and broken items raise."""

import importlib
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "grpo" / "environmental" / "receipts"))
build_dataset = importlib.import_module("build_dataset")


def _item(i, split):
    return {
        "id": f"q{i}",
        "prompt": f"Question {i}?",
        "answer": str(i),
        "gold_url": f"https://en.wikipedia.org/wiki/P{i}",
        "gold_quote": f"Quote {i}.",
        "family": "space" if i % 2 else "bridges",
        "page_id": "p",
        "split": split,
    }


ITEMS = [_item(i, "train") for i in range(10)] + [_item(i, "eval") for i in range(10, 30)]


def test_train_holds_only_train_items_and_test_only_eval_items():
    rows = build_dataset.split_rows(ITEMS, test_rows=5, seed=0)
    assert [r["id"] for r in rows["train"]] == [f"q{i}" for i in range(10)]
    test_ids = {r["id"] for r in rows["test"]}
    assert len(test_ids) == 5 and test_ids <= {f"q{i}" for i in range(10, 30)}
    assert set(rows["train"][0]) == {"prompt", "answer", "id", "gold_url", "gold_quote", "family"}


def test_test_sample_is_seeded():
    first = build_dataset.split_rows(ITEMS, test_rows=5, seed=0)["test"]
    assert first == build_dataset.split_rows(ITEMS, test_rows=5, seed=0)["test"]
    assert first != build_dataset.split_rows(ITEMS, test_rows=5, seed=1)["test"]


@pytest.mark.parametrize(
    ("items", "message"),
    [
        ([{**_item(0, "train"), "gold_url": ""}], "lacks"),
        ([_item(0, "holdout")], "split"),
        ([_item(0, "eval")], "test rows"),
    ],
)
def test_broken_items_raise(items, message):
    with pytest.raises(ValueError, match=message):
        build_dataset.split_rows(items, test_rows=2, seed=0)
