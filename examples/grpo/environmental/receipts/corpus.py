"""Crawl the Receipts corpus once with Firecrawl and keep it as a frozen snapshot.

Firecrawl ``search`` finds pages for each seed topic and ``scrape`` turns each into markdown. Every response is cached
under ``<out>/pages/<sha1(url)>.json``, so a rerun spends no credits on a page already fetched. The snapshot
(``<out>/corpus.jsonl``) is what training, eval and the judges' rerun read: none of them touch the live web.

    FIRECRAWL_API_KEY=fc-... python corpus.py --topics topics.yaml --out data/receipts --max-pages 40
"""

import argparse
import datetime as dt
import hashlib
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml
from quotes import canonical_url, word_count

logger = logging.getLogger(__name__)

API = "https://api.firecrawl.dev/v2"  # v1 returns HTTP 410 from 2026-12-10 15:00 UTC
MIN_PAGE_WORDS = 300
MAX_PAGE_CHARS = 60_000
REQUEST_PAUSE_S = 0.5
CREDIT_CHECK_EVERY = 10


def _post(path: str, body: dict, key: str, retries: int = 3) -> dict:
    data = json.dumps(body).encode()
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            f"{API}/{path}",
            data=data,
            method="POST",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read(300).decode("utf-8", "replace")
            if e.code in (429, 500, 502, 503) and attempt < retries:
                wait = 2 ** (attempt + 1)
                logger.warning("firecrawl %s http %s, retry in %ss: %s", path, e.code, wait, detail)
                time.sleep(wait)
                continue
            raise RuntimeError(f"firecrawl {path} http {e.code}: {detail}") from e
    raise AssertionError("unreachable")


def _credits(key: str) -> int | None:
    req = urllib.request.Request(f"{API}/team/credit-usage", headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read()).get("data", {})
            return data.get("remainingCredits", data.get("remaining_credits"))  # v2 is camelCase
    except Exception as e:  # a failed balance read must not stop the crawl
        logger.warning("credit read failed: %s", type(e).__name__)
        return None


class CreditBudgetSpent(Exception):
    """Raised when the crawl has spent its ``--max-credits`` budget."""


class CreditGuard:
    """Reads the team balance every ``CREDIT_CHECK_EVERY`` paid calls and raises once the run has spent its budget."""

    def __init__(self, key: str, start: int, budget: int):
        self.key, self.start, self.budget, self.calls = key, start, budget, 0

    def charge(self) -> None:
        self.calls += 1
        if self.calls % CREDIT_CHECK_EVERY:
            return
        now = _credits(self.key)
        spent = self.start - now if now is not None else None
        logger.info("credit check: %d calls, remaining=%s, spent=%s of budget %d", self.calls, now, spent, self.budget)
        if spent is not None and spent >= self.budget:
            raise CreditBudgetSpent(f"spent {spent} credits, budget {self.budget}")


def _search(query: str, sites: list[str], limit: int, key: str) -> list[dict]:
    site_filter = " OR ".join(f"site:{s}" for s in sites)
    resp = _post("search", {"query": f"{query} ({site_filter})", "limit": limit}, key)
    data = resp.get("data", [])
    if isinstance(data, dict):  # the v2 response shape nests results by source
        data = data.get("web", [])
    return [{"url": d.get("url"), "title": d.get("title", "")} for d in data if d.get("url")]


def _cache_path(out: Path, url: str) -> Path:
    return out / "pages" / f"{hashlib.sha1(canonical_url(url).encode()).hexdigest()}.json"


def _scrape(url: str, out: Path, key: str) -> dict | None:
    path = _cache_path(out, url)
    if path.exists():
        return json.loads(path.read_text())
    resp = _post("scrape", {"url": url, "formats": ["markdown"], "onlyMainContent": True}, key)
    data = resp.get("data") or {}
    meta = data.get("metadata") or {}
    record = {
        "url": meta.get("sourceURL") or url,
        "title": meta.get("title") or "",
        "markdown": data.get("markdown") or "",
        "status": meta.get("statusCode"),
        "fetched_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False))
    return record


def crawl(topics_file: Path, out: Path, max_pages: int, key: str, guard: CreditGuard) -> list[dict]:
    """Returns the snapshot rows written to ``<out>/corpus.jsonl``; pages too short or failed are skipped, and a spent
    credit budget ends the crawl early with the pages kept so far."""
    spec = yaml.safe_load(topics_file.read_text())
    sites, per_query = spec["sites"], spec["results_per_query"]
    seen: set[str] = set()
    rows: list[dict] = []
    per_family = max(1, max_pages // len(spec["families"]))
    try:
        _crawl_families(spec, sites, per_query, per_family, out, key, guard, seen, rows)
    except CreditBudgetSpent as e:
        logger.warning("stopping early: %s", e)
    with (out / "corpus.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def _crawl_families(spec, sites, per_query, per_family, out, key, guard, seen, rows) -> None:
    for family in spec["families"]:
        kept = 0
        for query in family["queries"]:
            if kept >= per_family:
                break
            guard.charge()
            hits = _search(query, sites, per_query, key)
            logger.info("search [%s] %r -> %d hits", family["name"], query, len(hits))
            time.sleep(REQUEST_PAUSE_S)
            for hit in hits:
                cu = canonical_url(hit["url"])
                if kept >= per_family or cu in seen:
                    continue
                seen.add(cu)
                if not _cache_path(out, hit["url"]).exists():
                    guard.charge()
                try:
                    page = _scrape(hit["url"], out, key)
                except RuntimeError as e:
                    logger.warning("scrape failed %s: %s", hit["url"], e)
                    continue
                time.sleep(REQUEST_PAUSE_S)
                text = (page or {}).get("markdown", "")
                if word_count(text) < MIN_PAGE_WORDS:
                    logger.info("skip short page (%d words) %s", word_count(text), hit["url"])
                    continue
                rows.append(
                    {
                        "page_id": _cache_path(out, page["url"]).stem[:12],
                        "url": page["url"],
                        "title": page["title"] or hit["title"],
                        "family": family["name"],
                        "split": family["split"],
                        "text": text[:MAX_PAGE_CHARS],
                        "fetched_at": page["fetched_at"],
                    }
                )
                kept += 1
                logger.info("kept [%s] %s (%d words)", family["name"], page["url"], word_count(text))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--topics", type=Path, default=Path(__file__).with_name("topics.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-pages", type=int, default=40)
    parser.add_argument(
        "--max-credits", type=int, required=True, help="stop once this run has spent this many credits"
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    log_file = args.out / f"crawl-{dt.datetime.now():%Y%m%d-%H%M%S}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file)],
    )
    key = os.environ.get("FIRECRAWL_API_KEY")
    if not key:
        logger.error("FIRECRAWL_API_KEY is not set")
        return 2
    before = _credits(key)
    if before is None:
        logger.error("cannot read the Firecrawl balance, so the credit cap cannot be enforced; not crawling")
        return 3
    logger.info(
        "start crawl: topics=%s out=%s max_pages=%d max_credits=%d credits_before=%s",
        args.topics,
        args.out,
        args.max_pages,
        args.max_credits,
        before,
    )
    rows = crawl(args.topics, args.out, args.max_pages, key, CreditGuard(key, before, args.max_credits))
    after = _credits(key)
    spent = before - after if after is not None else None
    logger.info("done: %d pages in snapshot, credits_after=%s, spent=%s, log=%s", len(rows), after, spent, log_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
