"""Receipts search index: BM25 ranking, title weight, snippets and URL lookup over a tiny corpus."""

import importlib
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "grpo" / "environmental" / "receipts"))
search_index = importlib.import_module("search_index")

FILLER = " ".join(f"filler{i}" for i in range(200))
ROWS = [
    {
        "url": "https://en.wikipedia.org/wiki/Golden_Gate_Bridge",
        "title": "Golden Gate Bridge",
        "text": f"{FILLER} The [Golden Gate Bridge](https://x.org/ggb) opened in 1937 across the strait.[3] {FILLER}",
    },
    {
        "url": "https://en.wikipedia.org/wiki/Mount_Etna",
        "title": "Mount Etna",
        "text": "Mount Etna is an active stratovolcano on the east coast of Sicily. It erupts often. " * 3,
    },
    {
        "url": "https://www.nps.gov/yose/",
        "title": "Yosemite",
        "text": "Yosemite was set aside in 1864; the bridge over the Merced River is small. "
        + "Granite cliffs rise above the valley floor. " * 3,
    },
]


@pytest.fixture(scope="module")
def index():
    return search_index.SearchIndex(ROWS)


def test_search_ranks_the_matching_page_first(index):
    hits = index.search("When did the Golden Gate Bridge open?")
    assert hits[0]["url"] == ROWS[0]["url"]
    assert index.search("Sicily stratovolcano")[0]["url"] == ROWS[1]["url"]


def test_title_match_outranks_a_passing_mention(index):
    # "bridge" appears once in the body of pages 0 and 2; page 0 is ten times longer but has it in the title.
    hits = index.search("bridge", k=3)
    assert [h["url"] for h in hits[:2]] == [ROWS[0]["url"], ROWS[2]["url"]]


def test_unknown_or_stopword_only_query_returns_no_hits(index):
    assert index.search("zzzqqq") == []
    assert index.search("what is the") == []


def test_k_limits_hits_and_nonmatching_pages_are_left_out(index):
    assert len(index.search("bridge", k=1)) == 1
    assert {h["url"] for h in index.search("Sicily", k=5)} == {ROWS[1]["url"]}


def test_snippet_is_the_matching_window_with_markdown_stripped_and_case_kept(index):
    snippet = index.search("Golden Gate Bridge 1937")[0]["snippet"]
    assert "The Golden Gate Bridge opened in 1937 across the strait. filler0" in snippet
    assert "](" not in snippet and "[3]" not in snippet
    assert len(snippet.split()) == search_index.SNIPPET_WORDS


def test_find_page_ignores_scheme_www_and_trailing_slash(index):
    assert index.find_page("http://nps.gov/yose") is ROWS[2]
    assert index.find_page("https://en.wikipedia.org/wiki/Golden_Gate_Bridge#History") is ROWS[0]
    assert index.find_page("https://en.wikipedia.org/wiki/Brooklyn_Bridge") is None


def test_best_window_picks_the_window_with_most_distinct_terms():
    text = "alpha " * 50 + "alpha beta gamma " + "delta " * 50
    window = search_index.best_window(text, ["alpha", "beta", "gamma"], width=5)
    assert {"beta", "gamma", "alpha"} <= set(window.split())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
