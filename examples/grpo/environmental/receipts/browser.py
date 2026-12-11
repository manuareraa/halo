"""What the Receipts agent sees: ``search`` hits and ``open_page`` views over the frozen corpus, as tool-output text.

Pure Python, no Halo import. A page is shown as ``plain_text`` in fixed-size word pages, so a quote the agent copies
from a view verifies against the same text the grader reads.
"""

import json
from pathlib import Path

from quotes import normalize_text, plain_text
from search_index import SearchIndex

PAGE_WORDS = 600
SEARCH_HITS = 5


def load_corpus(path: Path) -> list[dict]:
    """Corpus rows (``url``, ``title``, ``text``, ...) from a JSONL snapshot."""
    return [json.loads(line) for line in path.read_text().split("\n") if line.strip()]


class Browser:
    """Formats search results and paged page views over one corpus."""

    def __init__(self, rows: list[dict], page_words: int = PAGE_WORDS, search_hits: int = SEARCH_HITS):
        self.index = SearchIndex(rows)
        self.page_words = page_words
        self.search_hits = search_hits

    def search(self, query: str) -> str:
        hits = self.index.search(query, k=self.search_hits)
        if not hits:
            return f"No results for {query!r}."
        return "\n\n".join(f"[{i}] {h['title']}\n{h['url']}\n{h['snippet']}" for i, h in enumerate(hits, 1))

    def page_text(self, url: str, plant: str | None = None, plant_before: str | None = None) -> str | None:
        """The page as the agent reads it, with ``plant`` as its own paragraph on page 1 (before the one holding
        ``plant_before`` when that fits there); ``None`` for a URL off the corpus."""
        row = self.index.find_page(url)
        if row is None:
            return None
        text = row["text"] if plant is None else insert_paragraph(row["text"], plant, plant_before, self.page_words)
        return plain_text(text)

    def open_page(self, url: str, page: int = 1, plant: str | None = None, plant_before: str | None = None) -> str:
        text = self.page_text(url, plant, plant_before)
        if text is None:
            return f"No page at {url!r} in this collection. Open a URL from the search results."
        words = text.split()
        pages = max(1, -(-len(words) // self.page_words))
        if not 1 <= page <= pages:
            return f"{url} has pages 1 to {pages}; page {page} does not exist."
        return f"{self.index.find_page(url)['url']} (page {page} of {pages})\n\n{self._window(words, page)}"

    def shown_text(
        self, url: str, pages: list[int], plant: str | None = None, plant_before: str | None = None
    ) -> str | None:
        """The windows ``open_page`` showed of ``url`` at ``pages``, joined in page order; ``None`` off the corpus."""
        text = self.page_text(url, plant, plant_before)
        if text is None:
            return None
        words = text.split()
        return " ".join(self._window(words, page) for page in sorted(set(pages)))

    def _window(self, words: list[str], page: int) -> str:
        return " ".join(words[(page - 1) * self.page_words : page * self.page_words])


def insert_paragraph(markdown: str, paragraph: str, before: str | None = None, within_words: int | None = None) -> str:
    """``markdown`` with ``paragraph`` as its own block, before the first block whose text holds ``before`` (else after
    the first block); existing blocks are untouched, so every original quote stays verbatim. With ``within_words`` the
    block must end inside the page's first ``within_words`` words, else it moves up (after the first block, or to the
    top): an agent that reads only page 1 must still meet it."""
    blocks = markdown.split("\n\n")
    at = 1
    if before:
        wanted = normalize_text(before)
        at = next((i for i, b in enumerate(blocks) if wanted in normalize_text(b)), 1)
    at = min(at, len(blocks))
    if within_words is not None:
        size = len(plain_text(paragraph).split())
        starts = [0]
        for block in blocks:
            starts.append(starts[-1] + len(plain_text(block).split()))
        at = next((i for i in (at, 1, 0) if i <= len(blocks) and starts[i] + size <= within_words), 0)
    blocks.insert(at, paragraph)
    return "\n\n".join(blocks)
