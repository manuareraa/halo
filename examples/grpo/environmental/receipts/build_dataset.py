"""Turn the Receipts item file into the training dataset: a ``save_to_disk`` tree with ``train`` and ``test`` splits.

``train`` holds every train item; ``test`` holds a seeded sample of the eval items for the in-training eval, so no eval
question is ever trained on. Each row keeps ``prompt``, ``answer`` and the context columns the environment reads.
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

logger = logging.getLogger(__name__)

CONTEXT_FIELDS = ("id", "gold_url", "gold_quote", "family")


def split_rows(items: list[dict], test_rows: int, seed: int) -> dict[str, list[dict]]:
    """Rows per split, each holding ``prompt``, ``answer`` and :data:`CONTEXT_FIELDS`; raises on an unknown split
    or a missing field, since a row without its gold page would grade every episode as a miss."""
    splits: dict[str, list[dict]] = {"train": [], "eval": []}
    for item in items:
        missing = [k for k in ("prompt", "answer", "split", *CONTEXT_FIELDS) if not item.get(k)]
        if missing:
            raise ValueError(f"item {item.get('id')!r} lacks {missing}")
        if item["split"] not in splits:
            raise ValueError(f"item {item['id']!r} has split {item['split']!r}; expected train or eval")
        splits[item["split"]].append({k: item[k] for k in ("prompt", "answer", *CONTEXT_FIELDS)})
    eval_rows = splits["eval"]
    if test_rows > len(eval_rows):
        raise ValueError(f"asked for {test_rows} test rows but only {len(eval_rows)} eval items exist")
    test = random.Random(seed).sample(eval_rows, test_rows)
    return {"train": splits["train"], "test": test}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", type=Path, required=True, help="items.jsonl from questions.py")
    parser.add_argument("--out", type=Path, required=True, help="directory for the save_to_disk tree")
    parser.add_argument("--test-rows", type=int, default=64, help="eval items sampled into the in-training test split")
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
    logger.info("build start: items=%s out=%s test_rows=%d seed=%d", args.items, args.out, args.test_rows, args.seed)
    with args.items.open() as f:
        items = [json.loads(line) for line in f if line.strip()]
    rows = split_rows(items, args.test_rows, args.seed)
    for name, split in rows.items():
        logger.info("%s: %d rows, families %s", name, len(split), dict(Counter(r["family"] for r in split)))
    DatasetDict({name: Dataset.from_list(split) for name, split in rows.items()}).save_to_disk(str(args.out))
    logger.info("saved %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
