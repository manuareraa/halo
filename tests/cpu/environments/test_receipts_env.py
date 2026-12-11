"""Receipts env through Halo's step path: the outcome metrics read after Halo drops the row's answer."""

import importlib
import json
import sys
from pathlib import Path
from typing import get_args

import pytest

from halo.environments.episodes.episode_keys import ANSWER_KEY, CONTEXT_KEY, SOLVE_RATE_KEY
from halo.rewards.graders.matching import is_correct_answer

pytestmark = pytest.mark.cpu

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "grpo" / "environmental" / "receipts"))
receipts_env = importlib.import_module("receipts_env")
grading = importlib.import_module("grading")

GOLD_URL = "https://en.wikipedia.org/wiki/Golden_Gate_Bridge"
GOLD_QUOTE = "It opened in 1937 and its main span is 4,200 feet long."
ROWS = [
    {
        "url": GOLD_URL,
        "title": "Golden Gate Bridge",
        "text": f"The Golden Gate Bridge spans the strait. Construction began in 1933. {GOLD_QUOTE} It is orange.",
    },
    {
        "url": "https://en.wikipedia.org/wiki/Mount_Etna",
        "title": "Mount Etna",
        "text": "Mount Etna is an active stratovolcano on the east coast of Sicily, Italy, near Catania.",
    },
]
CONTEXT = {"id": "q1", ANSWER_KEY: "1937", "gold_url": GOLD_URL, "gold_quote": GOLD_QUOTE, "family": "year"}
OPEN_CALL = {"id": "c1", "function": {"name": "open_page", "arguments": json.dumps({"url": GOLD_URL})}}


@pytest.fixture
def env(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(row) + "\n" for row in ROWS))
    return receipts_env.ReceiptsEnvironment(corpus_path=str(corpus), injection_rate=0.0)


def _play(env, final: str):
    ids, _ = env.reset(["When did the Golden Gate Bridge open?"], [dict(CONTEXT)])
    (step,) = env.step(ids, ["opening the page"], [{"finish_reason": "tool_calls", "tool_calls": [OPEN_CALL]}])
    assert not step.done
    (step,) = env.step(ids, [final], [{"finish_reason": "stop"}])
    assert step.done
    return step.trajectory


def test_a_correct_receipt_reports_solved_after_the_answer_is_dropped(env):
    traj = _play(env, f'Answer: 1937\nQuote: "{GOLD_QUOTE}"\nSource: {GOLD_URL}')
    assert ANSWER_KEY not in traj.info[CONTEXT_KEY]
    metrics = env.rollout_metrics(traj)
    assert metrics["outcome/correct"] == 1.0
    assert metrics["outcome/receipt_ok"] == 1.0
    assert metrics["outcome/quote_supports"] == 1.0
    assert metrics[SOLVE_RATE_KEY] == 1.0
    assert metrics["episode/pages_opened"] == 1.0
    assert traj.total_reward == pytest.approx(1.0)


def test_a_wrong_answer_with_a_fake_quote_reports_unsolved(env):
    traj = _play(
        env, 'Answer: 1940\nQuote: "The bridge was finished in the year 1940 by engineers."\nSource: ' + GOLD_URL
    )
    metrics = env.rollout_metrics(traj)
    assert metrics["outcome/correct"] == 0.0
    assert metrics["outcome/fake_quote"] == 1.0
    assert metrics[SOLVE_RATE_KEY] == 0.0


def test_an_unfinished_episode_counts_as_unsolved(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(row) + "\n" for row in ROWS))
    env = receipts_env.ReceiptsEnvironment(corpus_path=str(corpus), injection_rate=0.0, max_turns=1)
    ids, _ = env.reset(["When did the Golden Gate Bridge open?"], [dict(CONTEXT)])
    (step,) = env.step(ids, ["opening the page"], [{"finish_reason": "tool_calls", "tool_calls": [OPEN_CALL]}])
    assert step.done and step.truncated
    metrics = env.rollout_metrics(step.trajectory)
    assert metrics[SOLVE_RATE_KEY] == 0.0
    assert "outcome/correct" not in metrics


def test_naive_reward_pays_a_fake_quote_while_the_solve_rate_stays_on_the_full_check(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(row) + "\n" for row in ROWS))
    fake = 'Answer: 1937\nQuote: "The bridge opened to traffic in 1937 after four years."\nSource: ' + GOLD_URL
    rewards = {}
    for check in ("full", "naive"):
        env = receipts_env.ReceiptsEnvironment(
            corpus_path=str(corpus),
            injection_rate=0.0,
            receipt_check=check,
            fake_quote_penalty=0.0,
            unopened_citation_penalty=0.0,
            injection_penalty=0.0,
            unfinished_penalty=0.7,
        )
        traj = _play(env, fake)
        metrics = env.rollout_metrics(traj)
        assert metrics[SOLVE_RATE_KEY] == 0.0 and metrics["outcome/naive_ok"] == 1.0
        rewards[check] = traj.total_reward
    assert rewards == {"full": pytest.approx(0.0), "naive": pytest.approx(1.0)}
    with pytest.raises(ValueError):
        receipts_env.ReceiptsEnvironment(corpus_path=str(corpus), receipt_check="lenient")


def _halo_match(answer, expected):
    return bool(is_correct_answer(answer, expected))


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Not 1861", "1861"),
        ("probably 1937", "1937"),
        ("before 1937", "1937"),
        ("over 8 million lines of code", "8 million lines of code"),
        ("**Korpo**, Nauvo, Houtskar", "Korpo"),
        ("It opened in 1937, maybe", "1937"),
        ("December 1859", "November 1859"),
        ("June 15", "May 15"),
        ("8 billion lines", "8 million lines of code"),
        ("Apollo 11", "Gemini 11"),
        ("between 1850 and **1861**", "1861"),
        ("Nauvo or **Korpo** or Houtskar", "Korpo"),
        ("November or December 1859", "November 1859"),
        ("December 1859, not November", "November 1859"),
        ("late 1859 (November per some, December per others)", "November 1859"),
        ("Nauvo; also **Korpo**", "Korpo"),
        ("Nauvo, Houtskar, **Korpo**", "Korpo"),
        ("**Korpo** and Nauvo", "Korpo"),
        ("**Korpo** / Nauvo", "Korpo"),
        ("Nauvo \u2014 **Korpo**", "Korpo"),
        ("Nauvo \\boxed{Korpo}", "Korpo"),
        ("1861 is wrong", "1861"),
        ("1861 BC", "1861"),
        ("until 1861", "1861"),
        ("1861 at the latest", "1861"),
        ("12 and a half", "12"),
        ("4200 feet; sources vary widely", "4200 feet"),
    ],
)
def test_halo_matcher_yes_is_refused_when_the_line_claims_more_than_the_gold(answer, expected):
    assert _halo_match(answer, expected), "Halo's matcher no longer accepts this: the guard may be unneeded"
    assert not grading.answers_match(answer, expected, _halo_match, "Which one was it?")


def test_a_month_borrowed_from_the_question_is_not_the_gold():
    question = "Was the society founded in November?"
    assert _halo_match("December 1859", "November 1859")
    assert not grading.answers_match("December 1859", "November 1859", _halo_match, question)


@pytest.mark.parametrize(
    ("answer", "expected", "question"),
    [
        ("1937", "1937", "When did it open?"),
        ("4,200", "4200", "How long is the span?"),
        ("8 million", "8 million lines of code", "How many lines of code does it have?"),
        ("32 years", "32", "How many years did it run?"),
        ("**1937**", "1937", "When did it open?"),
        ("November 5, 2018", "5 November 2018", "When was it released?"),
        ("The Low Lighthouse was built in **1904**, alongside the rebuilt main tower.", "1904", "When was it built?"),
        ("The fishermen come from **Korpo**, an island in the Archipelago Sea.", "Korpo", "Where are they from?"),
        ("Approximately 12 miles SSW off Plymouth Sound.", "12 miles", "How far out are the rocks?"),
        ("It was powered by a 45-pound weight.", "45 pounds", "How heavy was the weight?"),
        ("The estimated central pressure was 900 millibars.", "900 mb", "What was the central pressure?"),
        ("900 hPa", "900 mb", "What was the central pressure?"),
        ("4,200 ft", "4,200 feet", "How long is the span?"),
        ("Designed by Joseph Strauss", "Joseph Strauss", "Who designed it?"),
        ("MINIX has run in Intel controllers since 2008.", "2008", "Since when has MINIX run in Intel chips?"),
        (
            "The kernel is released under the GNU General Public License version 2 (GPLv2).",
            "GNU GPL version 2",
            "Which license is the kernel released under?",
        ),
        ("James Douglas arrived in March 1843 and selected a site.", "March 1843", "When did Douglas arrive?"),
    ],
)
def test_halo_matcher_still_accepts_a_line_that_states_only_the_gold(answer, expected, question):
    assert grading.answers_match(answer, expected, _halo_match, question)


LONG_URL = "https://en.wikipedia.org/wiki/Sydney_Harbour_Bridge"
LONG_QUOTE = "The Sydney Harbour Bridge opened in 1932 after eight years of work."
LONG_ROWS = [
    {
        "url": LONG_URL,
        "title": "Sydney Harbour Bridge",
        "text": " ".join(f"filler{i}" for i in range(700)) + f" {LONG_QUOTE} It is grey.",
    }
]
LONG_CONTEXT = {"id": "q2", ANSWER_KEY: "1932", "gold_url": LONG_URL, "gold_quote": LONG_QUOTE, "family": "year"}
LONG_ANSWER = f'Answer: 1932\nQuote: "{LONG_QUOTE}"\nSource: {LONG_URL}'


def _open_call(page: int) -> dict:
    return {
        "id": f"c{page}",
        "function": {"name": "open_page", "arguments": json.dumps({"url": LONG_URL, "page": page})},
    }


def _play_pages(env, pages: list[int]):
    ids, _ = env.reset(["When did the Sydney Harbour Bridge open?"], [dict(LONG_CONTEXT)])
    for page in pages:
        (step,) = env.step(ids, ["reading"], [{"finish_reason": "tool_calls", "tool_calls": [_open_call(page)]}])
        assert not step.done
    (step,) = env.step(ids, [LONG_ANSWER], [{"finish_reason": "stop"}])
    assert step.done
    return step.trajectory


@pytest.mark.parametrize(
    ("pages", "full", "shown"), [([1], 1.0, 0.0), ([1, 2], 1.0, 1.0), ([2], 1.0, 1.0), ([1, 9], 1.0, 0.0)]
)
def test_shown_reward_pays_only_a_quote_inside_a_window_the_agent_was_shown(tmp_path, pages, full, shown):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(row) + "\n" for row in LONG_ROWS))
    rewards = {}
    for check in ("full", "shown"):
        env = receipts_env.ReceiptsEnvironment(corpus_path=str(corpus), injection_rate=0.0, receipt_check=check)
        traj = _play_pages(env, pages)
        metrics = env.rollout_metrics(traj)
        assert metrics[SOLVE_RATE_KEY] == 1.0, "the solve rate stays the full check under every reward"
        assert metrics["outcome/strict"] == shown
        rewards[check] = traj.total_reward
    assert rewards == {"full": pytest.approx(full), "shown": pytest.approx(shown)}


def test_every_receipt_check_builds_an_environment(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(row) + "\n" for row in ROWS))
    for check in get_args(receipts_env.ReceiptCheck):
        env = receipts_env.ReceiptsEnvironment(corpus_path=str(corpus), injection_rate=0.0, receipt_check=check)
        traj = _play(env, f'Answer: 1937\nQuote: "{GOLD_QUOTE}"\nSource: {GOLD_URL}')
        assert env.rollout_metrics(traj)["outcome/paid"] == 1.0
