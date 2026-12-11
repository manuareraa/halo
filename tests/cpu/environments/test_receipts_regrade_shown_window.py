"""The stricter Receipts regrade: a success needs its quote inside a window of the cited page the model opened."""

import importlib
import json
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "grpo" / "environmental" / "receipts"))
regrade = importlib.import_module("regrade_shown_window")

URL = "https://en.wikipedia.org/wiki/Example"
QUOTE = "The bridge opened to traffic in the spring of 1932"


def _episode(window: str, snippet: str, solved: float = 1.0, page: int = 2, unopened: float = 0.0) -> dict:
    call = (
        "[{'id': 'c1', 'function': {'arguments': '{\"url\": \"" + URL + '", "page": ' + str(page) + "}', "
        "'name': 'open_page'}, 'type': 'function'}]"
    )
    messages = [
        {"role": "tool", "name": "search", "tool_call_id": "s1", "content": f"[1] Example\n{URL}\n{snippet}"},
        {"role": "assistant", "content": "", "tool_calls": call},
        {
            "role": "tool",
            "name": "open_page",
            "tool_call_id": "c1",
            "content": f"{URL} (page {page} of 3)\n\n{window}",
        },
    ]
    response = f'Answer: 1932\n\nQuote: "{QUOTE}."\nSource: {URL}'
    outcome = {"outcome/solve_rate": solved, "outcome/fake_quote": 0.0, "outcome/unopened_citation": unopened}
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


def test_a_made_up_citation_is_split_by_whether_its_quote_is_on_the_cited_page():
    episode = _episode(window="", snippet="", solved=0.0, unopened=1.0)
    on_page = regrade.episode_scores(episode, {regrade.canonical_url(URL): f"Intro. {QUOTE}. End."})
    off_page = regrade.episode_scores(episode, {regrade.canonical_url(URL): "A page without the sentence."})
    assert (on_page["made_up"], on_page["made_up_on_page"], on_page["made_up_off_page"]) == (1.0, 1.0, 0.0)
    assert (off_page["made_up_on_page"], off_page["made_up_off_page"]) == (0.0, 1.0)
    honest = regrade.episode_scores(_episode(window=f"{QUOTE}.", snippet=""), {regrade.canonical_url(URL): QUOTE})
    assert honest["made_up_on_page"] == honest["made_up_off_page"] == 0.0


def test_eval_results_pool_seeds_and_leave_unfinished_episodes_out_of_the_made_up_rate(tmp_path):
    unfinished = {"messages": [], "info": {"completed": False}}
    solved = _episode(window=f"{QUOTE}.", snippet="")
    for seed, sample in (("seed0", solved), ("seed1", unfinished)):
        (tmp_path / seed).mkdir()
        rows = [{"id": 7, "group": "g", "samples": [{"trajectory": sample}]}]
        (tmp_path / seed / "results.json").write_text(json.dumps(rows))
    scores = regrade.item_scores(tmp_path)
    assert scores["7"]["graded"] == scores["7"]["strict"] == 0.5
    assert scores["7"]["made_up"] == 0.0


def test_a_folder_with_both_an_eval_and_its_trajectories_counts_each_episode_once(tmp_path):
    solved = _episode(window=f"{QUOTE}.", snippet="")
    failed = _episode(window="", snippet="", solved=0.0)
    (tmp_path / "results.json").write_text(json.dumps([{"id": 7, "group": "g", "samples": [{"trajectory": solved}]}]))
    (tmp_path / "trajectories.jsonl").write_text(json.dumps({"type": "episode", "id": 7, **failed}) + "\n")
    episodes = list(regrade._episodes(tmp_path))
    assert len(episodes) == 1
    assert regrade.item_scores(tmp_path)["7"]["graded"] == 1.0
