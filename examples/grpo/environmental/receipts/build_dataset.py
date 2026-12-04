"""Turn the Receipts item file into two ``save_to_disk`` trees: the training dataset and the eval dataset.

Every item is checked again with the generator's current ``validate_item`` against its page, so the datasets hold only
items today's generator would write. Eval items are shuffled once by seed: the first ``--select-rows`` form ``select``
(the in-training eval and checkpoint choice, saved as the training tree's ``test`` split), the rest ``report`` (the
number we publish, never looked at while choosing). No eval question is ever trained on.
"""

import argparse
import datetime as dt
import json
import logging
import random
import sys
from collections import Counter
from pathlib import Path

from datasets import Dataset, DatasetDict
from questions import validate_item

logger = logging.getLogger(__name__)

CONTEXT_FIELDS = ("id", "gold_url", "gold_quote", "family")


def recheck_items(items: list[dict], page_texts: dict[str, str]) -> tuple[list[dict], Counter]:
    """Items that still pass ``validate_item`` on their own page, and a count of each rejection reason; raises when an
    item's page is not in the corpus, since that item could never be graded."""
    kept, rejects = [], Counter()
    for item in items:
        page = page_texts.get(item.get("page_id"))
        if page is None:
            raise ValueError(f"item {item.get('id')!r} names page {item.get('page_id')!r}, which the corpus lacks")
        reason = validate_item(item.get("prompt", ""), item.get("answer", ""), item.get("gold_quote", ""), page)
        if reason:
            rejects[reason] += 1
        else:
            kept.append(item)
    return kept, rejects


def split_rows(items: list[dict], select_rows: int, seed: int) -> dict[str, list[dict]]:
    """Rows for ``train``, ``select`` and ``report``, each holding ``prompt``, ``answer`` and :data:`CONTEXT_FIELDS`;
    raises on an unknown split or a missing field, since a row without its gold page would grade every episode as a
    miss, and when ``select`` would take every eval item."""
    splits: dict[str, list[dict]] = {"train": [], "eval": []}
    for item in items:
        missing = [k for k in ("prompt", "answer", "split", *CONTEXT_FIELDS) if not item.get(k)]
        if missing:
            raise ValueError(f"item {item.get('id')!r} lacks {missing}")
        if item["split"] not in splits:
            raise ValueError(f"item {item['id']!r} has split {item['split']!r}; expected train or eval")
        splits[item["split"]].append({k: item[k] for k in ("prompt", "answer", *CONTEXT_FIELDS)})
    eval_rows = sorted(splits["eval"], key=lambda r: r["id"])
    if not 0 < select_rows < len(eval_rows):
        raise ValueError(
            f"asked for {select_rows} select rows from {len(eval_rows)} eval items; report would be empty"
        )
    random.Random(seed).shuffle(eval_rows)
    return {"train": splits["train"], "select": eval_rows[:select_rows], "report": eval_rows[select_rows:]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", type=Path, required=True, help="items.jsonl from questions.py")
    parser.add_argument("--corpus", type=Path, required=True, help="the corpus the items were written from")
    parser.add_argument("--out", type=Path, required=True, help="training tree: train + test (= select)")
    parser.add_argument("--eval-out", type=Path, required=True, help="eval tree: select + report")
    parser.add_argument("--select-rows", type=int, default=100, help="eval items kept for in-training eval")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    log_file = args.log_dir / f"build-dataset-{dt.datetime.now():%Y%m%d-%H%M%S}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file)],
        force=True,
    )
    logger.info(
        "build start: items=%s corpus=%s out=%s eval_out=%s select_rows=%d seed=%d",
        args.items,
        args.corpus,
        args.out,
        args.eval_out,
        args.select_rows,
        args.seed,
    )
    with args.items.open() as f:
        items = [json.loads(line) for line in f if line.strip()]
    with args.corpus.open() as f:
        page_texts = {row["page_id"]: row["text"] for row in map(json.loads, f) if row}
    kept, rejects = recheck_items(items, page_texts)
    logger.info("recheck kept %d of %d items, rejects=%s", len(kept), len(items), dict(rejects))
    rows = split_rows(kept, args.select_rows, args.seed)
    for name, split in rows.items():
        logger.info("%s: %d rows, families %s", name, len(split), dict(Counter(r["family"] for r in split)))
    DatasetDict({"train": Dataset.from_list(rows["train"]), "test": Dataset.from_list(rows["select"])}).save_to_disk(
        str(args.out)
    )
    DatasetDict({name: Dataset.from_list(rows[name]) for name in ("select", "report")}).save_to_disk(
        str(args.eval_out)
    )
    logger.info("saved %s and %s", args.out, args.eval_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
