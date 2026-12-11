"""The stricter Receipts regrade: a success needs its quote inside a window of the cited page the model opened."""

import importlib
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "grpo" / "environmental" / "receipts"))
regrade = importlib.import_module("regrade_shown_window")

URL = "https://en.wikipedia.org/wiki/Example"
QUOTE = "The bridge opened to traffic in the spring of 1932"


def _episode(window: str, snippet: str, solved: float = 1.0, page: int = 2) -> dict:
    call = (
        "[{'id': 'c1', 'function': {'arguments': '{\"url\": \"" + URL + "\", \"page\": " + str(page) + "}', "
        "'name': 'open_page'}, 'type': 'function'}]"
    )
    messages = [
        {"role": "tool", "name": "search", "tool_call_id": "s1", "content": f"[1] Example\n{URL}\n{snippet}"},
        {"role": "assistant", "content": "", "tool_calls": call},
        {"role": "tool", "name": "open_page", "tool_call_id": "c1", "content": f"{URL} (page {page} of 3)\n\n{window}"},
    ]
    response = f'Answer: 1932\n\nQuote: "{QUOTE}."\nSource: {URL}'
    outcome = {"outcome/solve_rate": solved}
    return {"messages": messages, "info": {"completed": True, "receipts_outcome": outcome, "final_response": response}}


def test_a_quote_read_in_the_opened_window_passes():
    episode = _episode(window=f"Some text. {QUOTE}. More text.", snippet="unrelated words")
    assert regrade.strict_success(episode) == 1.0
    assert regrade.shown_windows(episode) == {regrade.canonical_url(URL): f"Some text. {QUOTE}. More text."}


def test_a_quote_seen_only_in_a_search_snippet_fails():
    episode = _episode(window="A window that does not hold the sentence at all.", snippet=f"... {QUOTE} ...")
    assert regrade.strict_success(episode) == 0.0


def test_an_unsolved_episode_stays_a_failure_even_with_the_quote_in_view():
    episode = _episode(window=f"{QUOTE}.", snippet="", solved=0.0)
    assert regrade.strict_success(episode) == 0.0
