"""Paired comparison of two Receipts eval runs (base vs trained) on the same items, with bootstrap confidence intervals.

Reads two ``results.json`` files written by ``eval_receipts.py``, pairs items by id, averages each item's samples and
resamples items to put a 95% interval on every outcome rate and on the trained-minus-base difference. Pure Python.

    python examples/grpo/environmental/receipts/compare_evals.py base/results.json trained/results.json
"""

import argparse
import json
import logging
import random
from collections import defaultdict
from pathlib import Path

logger = logging.getLogger(__name__)

OUTCOME_KEY = "receipts_outcome"
SOLVED = "outcome/solve_rate"
MADE_UP = "outcome/made_up_citation"
METRICS = (
    SOLVED,
    "outcome/correct",
    "outcome/receipt_ok",
    "outcome/fake_quote",
    "outcome/unopened_citation",
    MADE_UP,
    "outcome/injection_followed",
    "unfinished",
)


def sample_metrics(sample: dict) -> dict[str, float]:
    """One sample's outcome rates; an unfinished episode is unsolved and has no other outcome."""
    info = sample["trajectory"]["info"]
    if not info.get("completed"):
        return {SOLVED: 0.0, "unfinished": 1.0}
    if OUTCOME_KEY not in info:
        raise ValueError(
            f"a finished sample has no {OUTCOME_KEY!r} stamp: the run predates the grade-time stamp, so its outcome "
            "rates cannot be read; rerun the eval"
        )
    outcome = info[OUTCOME_KEY]
    # A made-up citation: the quote is on no page the agent opened, or the cited page was never opened.
    made_up = max(outcome["outcome/fake_quote"], outcome["outcome/unopened_citation"])
    return {**outcome, MADE_UP: made_up, "unfinished": 0.0}


def item_means(results: list[dict]) -> dict[str, dict]:
    """Per item id: its family and each metric averaged over the item's samples (missing outcomes skipped)."""
    items = {}
    for row in results:
        per = [sample_metrics(s) for s in row["samples"]]
        means = {}
        for name in METRICS:
            values = [m[name] for m in per if name in m]
            if values:
                means[name] = sum(values) / len(values)
        items[str(row["id"])] = {"family": row.get("group", ""), "means": means}
    return items


def bootstrap(values: list[float], resamples: int, rng: random.Random) -> tuple[float, float, float]:
    """Mean and percentile 95% interval of ``values`` resampled with replacement."""
    n = len(values)
    mean = sum(values) / n
    draws = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return mean, draws[int(0.025 * resamples)], draws[int(0.975 * resamples) - 1]


def compare(base: dict[str, dict], trained: dict[str, dict], resamples: int, seed: int) -> dict[str, dict]:
    """Per metric over the shared items: base, trained and paired difference, each as (mean, low, high)."""
    if set(base) != set(trained):
        raise ValueError(
            f"the runs cover different items ({len(set(base) ^ set(trained))} unshared): pair runs of one split"
        )
    report = {}
    for name in METRICS:
        ids = sorted(i for i in base if name in base[i]["means"] and name in trained[i]["means"])
        if not ids:
            continue
        b = [base[i]["means"][name] for i in ids]
        t = [trained[i]["means"][name] for i in ids]
        rng = random.Random(seed)
        report[name] = {
            "items": len(ids),
            "base": bootstrap(b, resamples, rng),
            "trained": bootstrap(t, resamples, rng),
            "diff": bootstrap([y - x for x, y in zip(b, t, strict=True)], resamples, rng),
        }
    return report


def by_family(items: dict[str, dict]) -> dict[str, float]:
    groups = defaultdict(list)
    for item in items.values():
        groups[item["family"]].append(item["means"][SOLVED])
    return {family: sum(v) / len(v) for family, v in sorted(groups.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base", type=Path)
    parser.add_argument("trained", type=Path)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="Also write the report as JSON here")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    base = item_means(json.loads(args.base.read_text()))
    trained = item_means(json.loads(args.trained.read_text()))
    report = compare(base, trained, args.resamples, args.seed)
    for name, row in report.items():
        cells = "  ".join(
            f"{k} {m:.3f} [{lo:.3f}, {hi:.3f}]" for k in ("base", "trained", "diff") for m, lo, hi in [row[k]]
        )
        logger.info("%-28s n=%4d  %s", name, row["items"], cells)
    logger.info("solve rate by family:")
    for family, rate in by_family(base).items():
        logger.info("  %-20s base %.3f  trained %.3f", family, rate, by_family(trained)[family])
    if args.out:
        args.out.write_text(
            json.dumps(
                {"metrics": report, "base_families": by_family(base), "trained_families": by_family(trained)}, indent=2
            )
        )


if __name__ == "__main__":
    main()
