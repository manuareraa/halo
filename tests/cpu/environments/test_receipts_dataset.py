"""Receipts dataset builder: eval items never reach train, select and report are disjoint and seeded, broken items
raise, and items the current generator rejects are dropped."""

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
EVAL_IDS = {f"q{i}" for i in range(10, 30)}


def test_train_holds_only_train_items_and_select_and_report_split_the_eval_items():
    rows = build_dataset.split_rows(ITEMS, select_rows=5, seed=0)
    assert [r["id"] for r in rows["train"]] == [f"q{i}" for i in range(10)]
    select, report = {r["id"] for r in rows["select"]}, {r["id"] for r in rows["report"]}
    assert len(select) == 5 and len(report) == 15
    assert select | report == EVAL_IDS and not select & report
    assert set(rows["train"][0]) == {"prompt", "answer", "id", "gold_url", "gold_quote", "family"}


def test_eval_split_is_seeded_and_ignores_item_order():
    first = build_dataset.split_rows(ITEMS, select_rows=5, seed=0)
    shuffled = build_dataset.split_rows(list(reversed(ITEMS)), select_rows=5, seed=0)
    assert (first["select"], first["report"]) == (shuffled["select"], shuffled["report"])
    assert first["select"] != build_dataset.split_rows(ITEMS, select_rows=5, seed=1)["select"]


@pytest.mark.parametrize(
    ("items", "message"),
    [
        ([{**_item(0, "train"), "gold_url": ""}], "lacks"),
        ([_item(0, "holdout")], "split"),
        ([_item(0, "eval"), _item(1, "eval")], "report would be empty"),
    ],
)
def test_broken_items_raise(items, message):
    with pytest.raises(ValueError, match=message):
        build_dataset.split_rows(items, select_rows=2, seed=0)


PAGE = "# Hoover Dam\n\nIt was constructed between 1931 and 1936 during the Great Depression.\n"


def _checked(question, answer, page_id="p"):
    return {
        "id": question,
        "prompt": question,
        "answer": answer,
        "gold_quote": "It was constructed between 1931 and 1936 during the Great Depression.",
        "page_id": page_id,
    }


def test_recheck_drops_items_the_current_generator_rejects_and_counts_why():
    good = _checked("In what year was construction of Hoover Dam completed?", "1936")
    leaked = _checked("In what year was construction of Hoover Dam completed in 1936?", "1936")
    absent = _checked("In what year was construction of Hoover Dam completed?", "1937")
    kept, rejects = build_dataset.recheck_items([good, leaked, absent], {"p": PAGE})
    assert kept == [good]
    assert rejects == {"answer_in_question": 1, "answer_not_in_sentence": 1}


def test_recheck_raises_on_an_item_whose_page_is_missing():
    with pytest.raises(ValueError, match="corpus lacks"):
        build_dataset.recheck_items([_checked("In what year was Hoover Dam done?", "1936", "gone")], {"p": PAGE})
