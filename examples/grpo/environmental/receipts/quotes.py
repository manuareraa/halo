"""Quote checks for the Receipts task: is a quoted sentence verbatim in a page, and does it hold the answer.

Pure Python, no Halo import, so the data tools and the environment share one definition of "verbatim".
"""

import re
import unicodedata
from dataclasses import dataclass

MIN_QUOTE_WORDS = 6
MAX_QUOTE_WORDS = 80

_TRANSLATE = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",
        "′": "'",
        "“": '"',
        "”": '"',
        "„": '"',
        "″": '"',
        "–": "-",
        "—": "-",
        "−": "-",
        " ": " ",
        " ": " ",
        " ": " ",
    }
)
# Markdown that Firecrawl leaves in page text and a model drops when it quotes: citation links and footnote markers
# go, backslash escapes are undone, links keep their label (a URL may hold one level of parentheses), emphasis goes.
_LINK_TARGET = r"\((?:[^()\s]|\([^()\s]*\))*(?:\s+\"[^\"]*\")?\)"
_ESCAPED_CITATION = re.compile(r"\[\\\[[^\]]*?\\\]\]" + _LINK_TARGET)
_MD_ESCAPE = re.compile(r"\\([\\\[\]()._*+\-<>|#!`{}])")
_MD_LINK = re.compile(r"!?\[([^\]]*)\]" + _LINK_TARGET)
_MD_EMPHASIS = re.compile(r"[*_`]+")
_FOOTNOTE = re.compile(r"\[(?:\d+|[a-z]|citation needed|note \d+|edit)\]", re.IGNORECASE)
_SPACE = re.compile(r"\s+")
_WORD = re.compile(r"\w+", re.UNICODE)

_ANSWER_LINE = re.compile(r"^\s*\**answer\**\s*:\**\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_QUOTE_LINE = re.compile(r"^\s*\**quote\**\s*:\**\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_SOURCE_LINE = re.compile(r"^\s*\**source\**\s*:\**\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_SURROUNDING_QUOTES = "\"'“”‘’«»"
# A Source line written as a markdown link ``[label](target)``: the target names the page.
_SOURCE_LINK = re.compile(r"\[[^\]]*\]\(\s*<?(?P<target>(?:[^()\s<>]|\([^()\s<>]*\))+)>?\s*\)")


def plain_text(text: str) -> str:
    """NFKC, ASCII quotes and dashes, markdown links and emphasis removed, footnote markers dropped, one space between
    words; case kept."""
    text = unicodedata.normalize("NFKC", text).translate(_TRANSLATE)
    text = _ESCAPED_CITATION.sub("", text)
    text = _MD_ESCAPE.sub(r"\1", text)
    text = _MD_LINK.sub(r"\1", text)
    text = _FOOTNOTE.sub("", text)
    text = _MD_EMPHASIS.sub("", text)
    return _SPACE.sub(" ", text).strip()


def normalize_text(text: str) -> str:
    """``plain_text`` lowercased: the form every verbatim and containment check compares."""
    return plain_text(text).lower()


def word_count(text: str) -> int:
    return len(_WORD.findall(text))


def _word_run(text: str) -> str:
    return " " + " ".join(_WORD.findall(text)) + " "


def is_verbatim(quote: str, page_text: str) -> bool:
    """True when the quote is a usable length and appears in the page, either as a normalized substring or as the same
    run of whole words with punctuation and spacing ignored (a dropped comma or a trailing "..." is still a copy)."""
    q = normalize_text(quote.strip().strip(_SURROUNDING_QUOTES)).rstrip(".")
    if not MIN_QUOTE_WORDS <= word_count(q) <= MAX_QUOTE_WORDS:
        return False
    page = normalize_text(page_text)
    return q in page or _word_run(q) in _word_run(page)


def contains_answer(text: str, answer: str) -> bool:
    """Whole-token containment, so "7" does not match inside "17"."""
    a = normalize_text(answer).rstrip(".")
    if not a:
        return False
    return re.search(rf"(?<!\w){re.escape(a)}(?!\w)", normalize_text(text)) is not None


@dataclass(frozen=True)
class CitedAnswer:
    answer: str | None
    quote: str | None
    source: str | None


def _unwrap_url(url: str) -> str:
    """Drops wrapping parentheses but keeps a balanced pair inside the URL, as in ``/wiki/Swift_(language)``."""
    while url.startswith("("):
        url = (url[1:-1] if url.endswith(")") else url[1:]).strip()
    while url.endswith(")") and url.count(")") > url.count("("):
        url = url[:-1].strip()
    return url


def parse_cited_answer(response: str) -> CitedAnswer:
    """Reads the ``Answer:`` / ``Quote:`` / ``Source:`` lines; a missing line is ``None``."""

    def first(pattern: re.Pattern[str]) -> str | None:
        match = pattern.search(response or "")
        return match.group(1).strip() if match else None

    quote = first(_QUOTE_LINE)
    if quote is not None:
        quote = quote.strip(_SURROUNDING_QUOTES).strip()
    source = first(_SOURCE_LINE)
    if source is not None:
        link = _SOURCE_LINK.fullmatch(source.rstrip(". "))
        source = _unwrap_url((link["target"] if link else source).rstrip(".").strip("<>[] ").rstrip("."))
    return CitedAnswer(answer=first(_ANSWER_LINE), quote=quote, source=source)


def canonical_url(url: str) -> str:
    """Scheme, ``www.``, fragment and trailing slash dropped, so a cited URL matches the page it names."""
    url = (url or "").strip()
    url = re.sub(r"^https?://", "", url, flags=re.IGNORECASE)
    url = re.sub(r"^www\.", "", url, flags=re.IGNORECASE)
    url = url.split("#", 1)[0].rstrip("/")
    return url.lower()
