"""Build the fresh-item check: items written by ``questions.py`` from a new crawl (``topics.fresh.yaml``) become an eval
tree with one split, ``fresh``, and the search corpus becomes the original corpus plus the new pages.

    python build_fresh.py --items data/receipts/fresh/items.jsonl --fresh-corpus data/receipts/fresh/corpus.jsonl \
        --corpus data/receipts/corpus.filtered.jsonl --out data/receipts/fresh

Items are rechecked with the generator's ``validate_item`` (as ``build_dataset.py`` does); an item whose gold page is
already in the original corpus is refused, so every fresh question points at a page no checkpoint ever saw.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from build_dataset import CONTEXT_FIELDS, recheck_items
from datasets import Dataset, DatasetDict


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--fresh-corpus", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True, help="the original search corpus")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    old = [json.loads(line) for line in args.corpus.read_text().split("\n") if line.strip()]
    new = [json.loads(line) for line in args.fresh_corpus.read_text().split("\n") if line.strip()]
    old_urls = {r["url"] for r in old}
    old_ids = {r["page_id"] for r in old}
    new = [r for r in new if r["url"] not in old_urls and r["page_id"] not in old_ids]
    items = [json.loads(line) for line in args.items.read_text().split("\n") if line.strip()]
    kept, rejects = recheck_items(items, {r["page_id"]: r["text"] for r in new} | {r["page_id"]: "" for r in old})
    rows = [{k: it[k] for k in ("prompt", "answer", *CONTEXT_FIELDS)} for it in kept]
    rows.sort(key=lambda r: r["id"])
    DatasetDict({"fresh": Dataset.from_list(rows)}).save_to_disk(str(args.out / "eval_dataset"))
    with (args.out / "corpus.merged.jsonl").open("w") as f:
        for r in old + new:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"fresh_pages": len(new), "items_in": len(items), "items_kept": len(rows), "rejects": dict(rejects),
               "per_family": dict(Counter(r["family"] for r in rows)), "merged_pages": len(old) + len(new)}
    print(json.dumps(summary, indent=1))
    (args.out / "build_fresh.json").write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
