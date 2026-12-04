"""Offline BM25 search over the frozen Receipts corpus: the engine behind the environment's ``search`` tool.

Pure Python, no Halo import. Title and body are scored as separate BM25 fields, so a title match is not diluted by a
long page, and each hit carries the page window that best matches the query.
"""

import math
import re
from collections import Counter

from quotes import canonical_url, normalize_text, plain_text

BM25_K1 = 1.5
BM25_B = 0.75
TITLE_WEIGHT = 2
SNIPPET_WORDS = 40

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "with",
    ]
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens of the normalized text, stopwords dropped."""
    return [t for t in _TOKEN.findall(normalize_text(text)) if t not in _STOPWORDS]


class _Field:
    """Term counts and lengths of one text field across the corpus, for its BM25 term weight."""

    def __init__(self, docs: list[list[str]]):
        self.tf = [Counter(d) for d in docs]
        self.length = [len(d) for d in docs]
        self.avg_length = (sum(self.length) / len(docs)) if docs else 0.0

    def weight(self, i: int, term: str) -> float:
        tf = self.tf[i][term]
        if not tf:
            return 0.0
        norm = BM25_K1 * (1 - BM25_B + BM25_B * self.length[i] / self.avg_length)
        return tf * (BM25_K1 + 1) / (tf + norm)


class SearchIndex:
    """BM25 over corpus rows (``url``, ``title``, ``text``); ``search`` ranks pages, ``find_page`` opens one by URL."""

    def __init__(self, rows: list[dict]):
        self.rows = rows
        self._by_url = {canonical_url(r["url"]): r for r in rows}
        self._fields = [
            _Field([tokenize(r["text"]) for r in rows]),
            _Field([tokenize(r.get("title", "")) for r in rows]),
        ]
        df: Counter[str] = Counter()
        for i in range(len(rows)):
            df.update(set(self._fields[0].tf[i]) | set(self._fields[1].tf[i]))
        n = len(rows)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def _score(self, i: int, terms: list[str]) -> float:
        body, title = self._fields
        return sum(self._idf[t] * (body.weight(i, t) + TITLE_WEIGHT * title.weight(i, t)) for t in terms)

    def search(self, query: str, k: int = 5) -> list[dict]:
        """Up to ``k`` hits, best first, as ``{"url", "title", "snippet"}``; no hits when no query term is indexed."""
        terms = [t for t in dict.fromkeys(tokenize(query)) if t in self._idf]
        if not terms:
            return []
        scored = sorted(((self._score(i, terms), i) for i in range(len(self.rows))), key=lambda p: (-p[0], p[1]))
        hits = []
        for score, i in scored[:k]:
            if score <= 0:
                break
            row = self.rows[i]
            hits.append({"url": row["url"], "title": row.get("title", ""), "snippet": best_window(row["text"], terms)})
        return hits

    def find_page(self, url: str) -> dict | None:
        """The row whose URL matches ``url`` up to scheme, ``www.``, fragment and trailing slash."""
        return self._by_url.get(canonical_url(url))


def best_window(text: str, terms: list[str], width: int = SNIPPET_WORDS) -> str:
    """The ``width``-word window of ``text`` (markdown stripped, case kept) holding the most distinct query terms; the
    first such run of windows is centred on its matches."""
    words = plain_text(text).split()
    if len(words) <= width:
        return " ".join(words)
    wanted = set(terms)
    keys = [set(_TOKEN.findall(w.lower())) & wanted for w in words]
    counts: Counter[str] = Counter()
    for key in keys[:width]:
        counts.update(key)
    best, run_start, run_end = len(counts), 0, 0
    for start in range(1, len(words) - width + 1):
        counts.subtract(keys[start - 1])
        counts.update(keys[start + width - 1])
        hit = sum(1 for c in counts.values() if c > 0)
        if hit > best:
            best, run_start, run_end = hit, start, start
        elif hit == best and run_end == start - 1:
            run_end = start
    start = (run_start + run_end) // 2  # centre the first best-scoring run of windows on its matches
    return " ".join(words[start : start + width])
