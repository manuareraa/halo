"""Drop clearly off-topic or listing pages from a crawled corpus: ``corpus.jsonl`` -> ``corpus.filtered.jsonl``.

``corpus.py`` crawls the live web, so a fresh crawl differs from ours; the published ``corpus.filtered.jsonl`` is the
corpus of record. This is the exact filter that made it from our crawl, kept so the step is reproducible and
reviewable. Logs every dropped and kept page to ``<out>.log``.

    python examples/grpo/environmental/receipts/filter_corpus.py data/receipts/corpus.jsonl \
        data/receipts/corpus.filtered.jsonl
"""

import argparse
import collections
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

DROP = {
    # search hits unrelated to their topic family
    "https://en.wikipedia.org/wiki/Robert_Kardashian",
    "https://en.wikipedia.org/wiki/Jesse_Eisenberg",
    "https://en.wikipedia.org/wiki/List_of_districts_of_Haryana",
    "https://en.wikipedia.org/wiki/JD_Vance",
    "https://en.wikipedia.org/wiki/Real_Sociedad",
    "https://en.wikipedia.org/wiki/Rob_Sand",
    "https://en.wikipedia.org/wiki/Russell_Crowe_filmography",
    # file listings, release READMEs, a category page, a table-of-contents page, a duplicate doc version
    "https://www.kernel.org/pub/linux/kernel/v6.x/",
    "https://docs.kernel.org/admin-guide/README.html",
    "https://www.kernel.org/doc/html/v4.16/admin-guide/README.html",
    "https://en.wikipedia.org/wiki/Category:Mobile_operating_systems",
    "https://kernel.org/doc/html/v4.12/index.html",
    "https://www.kernel.org/doc/html/v4.14/process/2.Process.html",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(args.out.with_suffix(".log"), "w")],
    )
    rows = [json.loads(line) for line in args.corpus.open() if line.strip()]
    logger.info(f"read {len(rows)} rows from {args.corpus}; drop list has {len(DROP)} urls")
    missing = DROP - {r["url"] for r in rows}
    if missing:
        logger.info(f"note: {len(missing)} drop urls are not in this crawl: {sorted(missing)}")
    keep = []
    for r in rows:
        if r["url"] in DROP:
            logger.info(f"drop [{r['family']}] {r['title']} ({len(r['text'].split())} words) {r['url']}")
        else:
            keep.append(r)
    with args.out.open("w") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for (split, family), n in sorted(collections.Counter((r["split"], r["family"]) for r in keep).items()):
        logger.info(f"kept {split:5} {family:22} {n}")
    logger.info(f"kept {len(keep)} rows -> {args.out}")


if __name__ == "__main__":
    main()
