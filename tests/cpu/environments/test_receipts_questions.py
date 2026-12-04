"""Receipts item writer: which sentences become candidates, which items survive validation, and dedup."""

import importlib
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "grpo" / "environmental" / "receipts"))
questions = importlib.import_module("questions")

PAGE = """# Hoover Dam

Hoover Dam is a concrete arch-gravity dam in the [Black Canyon](https://en.wikipedia.org/wiki/Black_Canyon) of the
Colorado River. It was constructed between 1931 and 1936 during the Great Depression.[4] It is short.

| Height | 726 ft |
|---|---|

- Opened in 1936 by President Franklin D. Roosevelt as a public works landmark of the era.

The dam impounds Lake Mead, the largest reservoir in the United States by volume when it is full.
"""


def test_candidates_keep_fact_sentences_and_drop_tables_lists_headings_and_short_lines():
    cands = questions.candidate_sentences(PAGE)
    assert "It was constructed between 1931 and 1936 during the Great Depression." in cands
    assert any(c.startswith("Hoover Dam is a concrete arch-gravity dam in the Black Canyon") for c in cands)
    assert not any("726" in c or "Roosevelt" in c or c.startswith("#") or c == "It is short." for c in cands)


def test_candidate_sentences_are_verbatim_in_their_page():
    for sentence in questions.candidate_sentences(PAGE):
        assert questions.is_verbatim(sentence, PAGE)


SENT = "It was constructed between 1931 and 1936 during the Great Depression."


@pytest.mark.parametrize(
    ("question", "answer", "reason"),
    [
        ("In what year was construction of Hoover Dam completed?", "1936", None),
        ("In what year was construction of Hoover Dam completed in 1936?", "1936", "answer_in_question"),
        ("In what year was construction of Hoover Dam completed?", "1937", "answer_not_in_sentence"),
        ("When?", "1936", "question_length"),
        (
            "In what year was construction of Hoover Dam completed?",
            "the year one thousand nine hundred",
            "answer_length",
        ),
        ("", "1936", "empty"),
        ("In what year was construction of the dam completed?", "1936", "no_named_subject"),
    ],
)
def test_validate_item_names_the_first_failed_check(question, answer, reason):
    assert questions.validate_item(question, answer, SENT, PAGE) == reason


def test_validate_item_rejects_a_sentence_not_on_the_page():
    made_up = "It was constructed between 1931 and 1936 by a private railway company."
    assert questions.validate_item(
        "Who built Hoover Dam between 1931 and 1936?", "private railway company", made_up, PAGE
    ) == ("sentence_not_verbatim")


@pytest.mark.parametrize(
    ("question", "sentence", "reason"),
    [
        ("Who was the ship's First Officer on RMS Oceanic who left last?", SENT, "vague_subject"),
        ("What category was the hurricane when it reached western Cuba?", SENT, "vague_subject"),
        ("One of the proposed Ohio River bridge sites was which city?", SENT, "vague_subject"),
        (
            "When was the Mars Exploration Rover overview retrieved?",
            "Retrieved Oct 8, 2026. 41. ↑Mars rovers.",
            "citation_text",
        ),
        (
            "On what date did President Harry Truman attend the Grand Coulee Dam ceremony?",
            "At a ceremony on October 1, 1952, President Harry S.",
            "cut_at_initial",
        ),
    ],
)
def test_validate_item_rejects_vague_subjects_citation_text_and_cut_sentences(question, sentence, reason):
    assert questions.validate_item(question, "1936", sentence, PAGE) == reason


def test_validate_item_keeps_a_named_subject_that_shares_a_kind_word():
    question = "In what year was construction of the Hoover Dam on the Colorado River completed?"
    assert questions.validate_item(question, "1936", SENT, PAGE) is None


def test_validate_item_rejects_site_boilerplate():
    sentence = "Wikimedia Commons has media related to Stone Arch Bridge (Minneapolis)."
    question = "Which online repository hosts media about the Stone Arch Bridge in Minneapolis?"
    assert questions.validate_item(question, "Wikimedia Commons", sentence, PAGE) == "site_boilerplate"


def test_drop_unanswerable_keeps_only_items_judged_ok(tmp_path):
    items = [{"prompt": f"Question {i} about Hoover Dam?", "answer": str(i)} for i in range(3)]
    client = questions.ChatClient("http://127.0.0.1:9", "m", "k", max_total_tokens=10**6, cache_dir=tmp_path)
    client._post = lambda prompt, retries: '[{"n": 1, "ok": true}, {"n": 2, "ok": false}]'
    kept, rejects = questions.drop_unanswerable(items, client)
    assert kept == items[:1]
    assert rejects == {"judged_vague": 1, "judge_missing": 1, "judge_error": 0}


def test_drop_unanswerable_drops_a_batch_whose_call_fails(tmp_path):
    items = [{"prompt": "Question about Hoover Dam?", "answer": "1936"}]
    client = questions.ChatClient("http://127.0.0.1:9", "m", "k", max_total_tokens=0, cache_dir=tmp_path)
    kept, rejects = questions.drop_unanswerable(items, client)
    assert kept == [] and rejects["judge_error"] == 1


def _item(prompt, quote):
    return {"prompt": prompt, "gold_quote": quote}


def test_drop_near_duplicates_keeps_first_of_reworded_questions_and_repeated_quotes():
    items = [
        _item("In what year was construction of Hoover Dam completed?", SENT),
        _item("In what year was construction of the Hoover Dam completed?", "Another sentence about a dam in 1936."),
        _item("Which lake does Hoover Dam impound on the Colorado River?", SENT),
        _item("Which lake does Hoover Dam impound on the Colorado River?", "The dam impounds Lake Mead, the largest."),
    ]
    kept = questions.drop_near_duplicates(items)
    assert [k["gold_quote"] for k in kept] == [SENT, "The dam impounds Lake Mead, the largest."]


def test_parse_reply_reads_fenced_json_and_returns_empty_on_garbage():
    reply = 'Sure:\n```json\n[{"n": 1, "question": "Q?", "answer": "A"}, "junk"]\n```'
    assert questions.parse_reply(reply) == [{"n": 1, "question": "Q?", "answer": "A"}]
    assert questions.parse_reply("no list here") == []
    assert questions.parse_reply("[not json]") == []


def test_chat_client_refuses_a_call_past_its_token_budget(tmp_path):
    client = questions.ChatClient("http://127.0.0.1:9", "m", "k", max_total_tokens=10, cache_dir=tmp_path)
    client.prompt_tokens = 10
    with pytest.raises(questions.TokenBudgetSpent):
        client.complete("hi")


def test_chat_client_serves_a_cached_reply_without_a_call_or_budget(tmp_path):
    first = questions.ChatClient("http://127.0.0.1:9", "m", "k", max_total_tokens=10**6, cache_dir=tmp_path)
    first._post = lambda prompt, retries: f"reply to {prompt}"
    assert first.complete("hi") == "reply to hi"
    again = questions.ChatClient("http://127.0.0.1:9", "m", "k", max_total_tokens=0, cache_dir=tmp_path)
    assert again.complete("hi") == "reply to hi" and again.cache_hits == 1
    with pytest.raises(questions.TokenBudgetSpent):
        again.complete("a new prompt")


def test_chat_client_retries_a_timeout_then_raises_chat_failed(tmp_path, monkeypatch):
    attempts = []

    def time_out(*args, **kwargs):
        attempts.append(1)
        raise TimeoutError("The read operation timed out")

    monkeypatch.setattr(questions.urllib.request, "urlopen", time_out)
    monkeypatch.setattr(questions.time, "sleep", lambda s: None)
    client = questions.ChatClient("http://127.0.0.1:9", "m", "k", max_total_tokens=10**6, cache_dir=tmp_path)
    with pytest.raises(questions.ChatFailed):
        client.complete("hi", retries=2)
    assert len(attempts) == 3 and not list(tmp_path.iterdir())


@pytest.mark.parametrize("answer", ["12,500km", "June1", "52.4million acres", "314MW", "97percent", "18:00UTC"])
def test_validate_item_rejects_an_answer_glued_to_its_unit_or_day(answer):
    sentence = f"The Hoover Dam figure recorded for the Colorado River project was {answer} in the final survey."
    page = f"# Hoover Dam\n\n{sentence}\n"
    question = "What figure was recorded for the Hoover Dam project in the final survey?"
    assert questions.validate_item(question, answer, sentence, page) == "glued_answer"


@pytest.mark.parametrize("answer", ["M62", "240Pu", "J2EE", "WFPC2", "12,500 km", "June 1", "1960s", "21st"])
def test_validate_item_keeps_codes_and_spaced_units(answer):
    sentence = f"The Hoover Dam figure recorded for the Colorado River project was {answer} in the final survey."
    page = f"# Hoover Dam\n\n{sentence}\n"
    question = "What figure was recorded for the Hoover Dam project in the final survey?"
    assert questions.validate_item(question, answer, sentence, page) is None
