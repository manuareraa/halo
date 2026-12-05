"""Receipts quote checks: what counts as a verbatim quote, a contained answer and a parsed cited answer."""

import importlib
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu

# The Receipts modules are a recipe's scripts, imported as siblings, so the recipe folder goes on the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "grpo" / "environmental" / "receipts"))
quotes = importlib.import_module("quotes")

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
        "It opened in 1937, and its main span is 4,200 feet 1,280 m long",  # punctuation added and dropped
        "the longest and tallest suspension bridge in the world, a record it held...",  # dash swapped, trailing dots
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
        "It opened in 1937 and its main span is 4,200 feet long.",  # a word dropped
        "It opened in 1937 and its main span is 4200 feet",  # digits regrouped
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


@pytest.mark.parametrize(
    "line",
    [
        "Source: https://en.wikipedia.org/wiki/Swift_(programming_language)",
        "Source: https://en.wikipedia.org/wiki/Swift_(programming_language).",
        "Source: <https://en.wikipedia.org/wiki/Swift_(programming_language)>",
        "Source: (https://en.wikipedia.org/wiki/Swift_(programming_language))",
        "Source: [Swift](https://en.wikipedia.org/wiki/Swift_(programming_language))",
    ],
)
def test_parse_cited_answer_keeps_the_parentheses_a_url_owns(line):
    assert quotes.parse_cited_answer(line).source == "https://en.wikipedia.org/wiki/Swift_(programming_language)"


def test_parse_cited_answer_still_drops_wrapping_parentheses():
    assert quotes.parse_cited_answer("Source: (https://en.wikipedia.org/wiki/Mount_Etna)").source == (
        "https://en.wikipedia.org/wiki/Mount_Etna"
    )


def test_parse_cited_answer_leaves_missing_lines_none():
    parsed = quotes.parse_cited_answer("Answer: 1937")
    assert parsed.answer == "1937"
    assert parsed.quote is None
    assert parsed.source is None


def test_canonical_url_ignores_scheme_www_fragment_and_trailing_slash():
    assert quotes.canonical_url("https://www.NPS.gov/yose/#history") == quotes.canonical_url("http://nps.gov/yose/")
    assert quotes.canonical_url("https://nps.gov/yose") != quotes.canonical_url("https://nps.gov/yell")


def test_plain_text_drops_escaped_citation_links_and_keeps_labels_of_urls_with_parentheses():
    raw = (
        'Mercury is a [chemical element](https://en.wikipedia.org/wiki/Mercury_(element) "Mercury (element)").[\\[1\\]]'
        "(https://en.wikipedia.org/wiki/Mercury#cite_note-1) Its symbol is Hg\\[edit\\] and it melts at \\-38.83 C."
    )
    assert quotes.plain_text(raw) == "Mercury is a chemical element. Its symbol is Hg and it melts at -38.83 C."
    assert quotes.is_verbatim("Mercury is a chemical element. Its symbol is Hg and it melts", raw)
