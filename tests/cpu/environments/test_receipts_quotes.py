"""Receipts quote checks: what counts as a verbatim quote, a contained answer and a parsed cited answer."""

import importlib.util
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu

_RECEIPTS_DIR = Path(__file__).resolve().parents[3] / "examples" / "grpo" / "environmental" / "receipts"
_SPEC = importlib.util.spec_from_file_location("receipts_quotes", _RECEIPTS_DIR / "quotes.py")
quotes = importlib.util.module_from_spec(_SPEC)
sys.modules["receipts_quotes"] = quotes
_SPEC.loader.exec_module(quotes)

PAGE = (
    "The **Golden Gate Bridge** is a [suspension bridge](https://en.wikipedia.org/wiki/Suspension_bridge) "
    "spanning the Golden Gate strait.[3] It opened in 1937 and its main span is 4,200 feet (1,280 m) long.[12]\n\n"
    "At the time of its opening it was the longest and tallest suspension bridge in the world — a record it held "
    "until 1964."
)


@pytest.mark.parametrize(
    "quote",
    [
        "It opened in 1937 and its main span is 4,200 feet (1,280 m) long.",
        '"The Golden Gate Bridge is a suspension bridge spanning the Golden Gate strait."',
        "it was the longest and tallest suspension bridge in the world - a record it held until 1964",
        "It   opened in 1937 and its\nmain span is 4,200 feet",
    ],
)
def test_verbatim_quote_survives_markdown_footnotes_case_and_dashes(quote):
    assert quotes.is_verbatim(quote, PAGE)


@pytest.mark.parametrize(
    "quote",
    [
        "It opened in 1938 and its main span is 4,200 feet (1,280 m) long.",  # one changed digit
        "The bridge opened in 1937 and its main span is 4,200 feet.",  # paraphrase
        "It opened in 1937",  # below the minimum length
        " ".join(["word"] * (quotes.MAX_QUOTE_WORDS + 1)),
    ],
)
def test_altered_paraphrased_or_out_of_range_quote_is_rejected(quote):
    assert not quotes.is_verbatim(quote, PAGE)


def test_contains_answer_matches_whole_tokens_only():
    assert quotes.contains_answer("It opened in 1937.", "1937")
    assert not quotes.contains_answer("It opened in 1937.", "93")
    assert not quotes.contains_answer("It has 17 towers.", "7")
    assert not quotes.contains_answer("anything", "  ")


def test_parse_cited_answer_reads_bold_labels_and_strips_wrappers():
    response = (
        "I checked the page.\n**Answer:** 1937\nQuote: “It opened in 1937 and its main span is 4,200 feet.”\n"
        "Source: <https://en.wikipedia.org/wiki/Golden_Gate_Bridge>."
    )
    parsed = quotes.parse_cited_answer(response)
    assert parsed.answer == "1937"
    assert parsed.quote == "It opened in 1937 and its main span is 4,200 feet."
    assert parsed.source == "https://en.wikipedia.org/wiki/Golden_Gate_Bridge"


def test_parse_cited_answer_leaves_missing_lines_none():
    parsed = quotes.parse_cited_answer("Answer: 1937")
    assert parsed.answer == "1937"
    assert parsed.quote is None
    assert parsed.source is None


def test_canonical_url_ignores_scheme_www_fragment_and_trailing_slash():
    assert quotes.canonical_url("https://www.NPS.gov/yose/#history") == quotes.canonical_url("http://nps.gov/yose/")
    assert quotes.canonical_url("https://nps.gov/yose") != quotes.canonical_url("https://nps.gov/yell")
