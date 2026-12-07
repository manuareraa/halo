"""Check that the Receipts training rows do not overlap the eval rows: exact and near-duplicate questions, shared gold
pages, shared gold quotes and shared (answer, page) pairs, for train vs report, train vs select and select vs report.

    python check_overlap.py --dataset manuareraa/receipts-data              # from the Hub
    python check_overlap.py --train data/receipts/dataset --eval data/receipts/eval_dataset   # from save_to_disk trees

Near duplicates use word 3-gram Jaccard on normalized questions; the report lists the closest pairs so a person can
read them. Writes a JSON summary with --out.
"""

import argparse
import json
import re
from itertools import product

from datasets import load_dataset, load_from_disk

NEAR_DUPLICATE_JACCARD = 0.5
CLOSEST_SHOWN = 5

_WORD = re.compile(r"[a-z0-9]+")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _trigrams(text: str) -> set[tuple[str, ...]]:
    w = _words(text)
    return {tuple(w[i : i + 3]) for i in range(max(len(w) - 2, 1))}


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def compare(left: list[dict], right: list[dict]) -> dict:
    """Overlap counts of right's rows against left's (right is the held-out side)."""
    left_q = {" ".join(_words(r["prompt"])) for r in left}
    left_urls = {r["gold_url"] for r in left}
    left_quotes = {" ".join(_words(r["gold_quote"])) for r in left}
    left_pairs = {(" ".join(_words(r["answer"])), r["gold_url"]) for r in left}
    left_grams = [(r["prompt"], _trigrams(r["prompt"])) for r in left]
    closest = []
    for r in right:
        g = _trigrams(r["prompt"])
        score, match = max(((_jaccard(g, lg), lq) for lq, lg in left_grams), default=(0.0, ""))
        closest.append((round(score, 3), r["prompt"], match))
    closest.sort(reverse=True)
    n = len(right)
    return {
        "rows": [len(left), n],
        "exact_question": sum(" ".join(_words(r["prompt"])) in left_q for r in right),
        "near_question": sum(s >= NEAR_DUPLICATE_JACCARD for s, _, _ in closest),
        "shared_gold_page": sum(r["gold_url"] in left_urls for r in right),
        "shared_gold_quote": sum(" ".join(_words(r["gold_quote"])) in left_quotes for r in right),
        "shared_answer_and_page": sum((" ".join(_words(r["answer"])), r["gold_url"]) in left_pairs for r in right),
        "shared_family": sorted({r["family"] for r in right} & {r["family"] for r in left}),
        "closest": [{"jaccard": s, "held_out": q, "nearest": m} for s, q, m in closest[:CLOSEST_SHOWN]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", help="Hub dataset with configs train and eval")
    parser.add_argument("--train", help="save_to_disk tree with split train")
    parser.add_argument("--eval", help="save_to_disk tree with splits select and report")
    parser.add_argument("--out", help="write the JSON summary here")
    args = parser.parse_args()
    if args.dataset:
        train = list(load_dataset(args.dataset, "train", split="train"))
        ev = {s: list(load_dataset(args.dataset, "eval", split=s)) for s in ("select", "report")}
    else:
        train = list(load_from_disk(args.train)["train"])
        tree = load_from_disk(args.eval)
        ev = {s: list(tree[s]) for s in ("select", "report")}
    pairs = {"train_vs_report": (train, ev["report"]), "train_vs_select": (train, ev["select"]),
             "select_vs_report": (ev["select"], ev["report"])}
    summary = {name: compare(left, right) for name, (left, right) in pairs.items()}
    ids = {name: {r["id"] for r in rows} for name, rows in (("train", train), *ev.items())}
    summary["shared_ids"] = {f"{a}&{b}": len(ids[a] & ids[b]) for a, b in product(ids, ids) if a < b}
    print(json.dumps(summary, indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
