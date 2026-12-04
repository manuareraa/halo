"""Write Receipts quiz items from the frozen corpus: one checkable fact per item, with its gold page and quote.

Candidate sentences come from each page. An LLM behind any OpenAI-compatible endpoint writes a question whose short
answer sits in the sentence, and ``validate_item`` keeps only items a grader can check without the LLM.

    python questions.py --corpus data/receipts/corpus.jsonl --out data/receipts/items.jsonl --max-total-tokens 400000
"""

import argparse
import datetime as dt
import hashlib
import json
import logging
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from quotes import contains_answer, is_verbatim, normalize_text, word_count

logger = logging.getLogger(__name__)

MIN_SENTENCE_WORDS = 10
MAX_SENTENCE_WORDS = 45
MAX_ANSWER_WORDS = 5
MIN_QUESTION_WORDS = 6
MAX_QUESTION_WORDS = 40
NEAR_DUPLICATE_JACCARD = 0.7
SENTENCES_PER_CALL = 6

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")
_MD_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_FOOTNOTE = re.compile(r"\[(?:\d+|[a-z]|citation needed|note \d+)\]", re.IGNORECASE)
_HAS_FACT = re.compile(r"\d|\b[A-Z][a-z]+\s+[A-Z][a-z]+")
_NAMED_SUBJECT = re.compile(r"\s(?:[A-Z][\w'-]*|\d)")
_NOISE = re.compile(r"https?://|www\.|\||^#|^\s*[-*+]\s|^\s*\d+\.\s|\{|\}|\\")

_PROMPT = """You write quiz questions for a research agent that must find the answer on the web.
Page title: {title}

For each numbered sentence below, write one question whose answer is a short span (1-5 words) copied exactly from
that sentence: a number, date, name or place. The question must:
- name its subject in full, so it makes sense without the page or the sentence;
- not contain the answer;
- have exactly one correct answer.
If a sentence holds no such fact, skip it.

Sentences:
{sentences}

Reply with only a JSON list: [{{"n": <sentence number>, "question": "...", "answer": "..."}}]"""


def split_sentences(markdown: str) -> list[str]:
    """Plain sentences from page markdown: links keep their label, footnote markers go, list and table lines are
    dropped."""
    out: list[str] = []
    for block in re.split(r"\n\s*\n", markdown):
        if _NOISE.search(block.lstrip()[:3]) or "|" in block:
            continue
        text = _FOOTNOTE.sub("", _MD_LINK.sub(r"\1", block))
        text = re.sub(r"\s+", " ", text).strip()
        out.extend(s.strip() for s in _SENTENCE_END.split(text) if s.strip())
    return out


def candidate_sentences(markdown: str) -> list[str]:
    """Sentences that carry a checkable fact and quote cleanly."""
    return [
        s
        for s in split_sentences(markdown)
        if MIN_SENTENCE_WORDS <= word_count(s) <= MAX_SENTENCE_WORDS
        and _HAS_FACT.search(s)
        and not _NOISE.search(s)
        and s[-1] in ".!?"
    ]


def validate_item(question: str, answer: str, sentence: str, page_text: str) -> str | None:
    """The reason an item fails, or ``None`` when a grader can check it from the page alone."""
    if not question or not answer:
        return "empty"
    if not MIN_QUESTION_WORDS <= word_count(question) <= MAX_QUESTION_WORDS:
        return "question_length"
    if not 1 <= word_count(answer) <= MAX_ANSWER_WORDS:
        return "answer_length"
    if not _NAMED_SUBJECT.search(question):
        return "no_named_subject"
    if not is_verbatim(sentence, page_text):
        return "sentence_not_verbatim"
    if not contains_answer(sentence, answer):
        return "answer_not_in_sentence"
    if contains_answer(question, answer):
        return "answer_in_question"
    return None


def _word_set(text: str) -> set[str]:
    return set(re.findall(r"\w+", normalize_text(text)))


def drop_near_duplicates(items: list[dict]) -> list[dict]:
    """Keeps the first of any items whose questions share most of their words, or that repeat a gold quote."""
    kept: list[dict] = []
    seen_words: list[set[str]] = []
    seen_quotes: set[str] = set()
    for item in items:
        quote = normalize_text(item["gold_quote"])
        sh = _word_set(item["prompt"])
        if quote in seen_quotes or any(len(sh & o) / len(sh | o) >= NEAR_DUPLICATE_JACCARD for o in seen_words):
            continue
        kept.append(item)
        seen_words.append(sh)
        seen_quotes.add(quote)
    return kept


def parse_reply(content: str) -> list[dict]:
    """The JSON list in an LLM reply, tolerating a code fence or text around it; ``[]`` when there is none."""
    match = re.search(r"\[.*\]", content or "", re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    return [d for d in data if isinstance(d, dict)]


class TokenBudgetSpent(Exception):
    """Raised when generation has used its ``--max-total-tokens`` budget."""


class ChatClient:
    """Minimal OpenAI-compatible chat client that counts tokens and refuses calls past its budget."""

    def __init__(self, base_url: str, model: str, api_key: str, max_total_tokens: int):
        self.base_url, self.model, self.api_key = base_url.rstrip("/"), model, api_key
        self.max_total_tokens = max_total_tokens
        self.prompt_tokens = self.completion_tokens = self.calls = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def complete(self, prompt: str, retries: int = 3) -> str:
        if self.total_tokens >= self.max_total_tokens:
            raise TokenBudgetSpent(f"used {self.total_tokens} tokens, budget {self.max_total_tokens}")
        body = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
                "max_tokens": 2000,
            }
        ).encode()
        for attempt in range(retries + 1):
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=body,
                method="POST",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    resp = json.loads(r.read())
                break
            except urllib.error.HTTPError as e:
                detail = e.read(300).decode("utf-8", "replace")
                if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise RuntimeError(f"chat http {e.code}: {detail}") from e
        usage = resp.get("usage") or {}
        self.prompt_tokens += usage.get("prompt_tokens", 0)
        self.completion_tokens += usage.get("completion_tokens", 0)
        self.calls += 1
        return resp["choices"][0]["message"].get("content") or ""


def generate(rows: list[dict], client: ChatClient, per_page: int, seed: int) -> tuple[list[dict], dict[str, int]]:
    """Returns the kept items and a count of each rejection reason; a spent token budget ends generation early."""
    rng = random.Random(seed)
    items: list[dict] = []
    rejects: dict[str, int] = {}
    try:
        for row in rows:
            cands = candidate_sentences(row["text"])
            rng.shuffle(cands)
            cands = cands[:per_page]
            for start in range(0, len(cands), SENTENCES_PER_CALL):
                batch = cands[start : start + SENTENCES_PER_CALL]
                numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(batch))
                reply = parse_reply(client.complete(_PROMPT.format(title=row["title"], sentences=numbered)))
                for d in reply:
                    n = d.get("n")
                    if not isinstance(n, int) or not 1 <= n <= len(batch):
                        rejects["bad_index"] = rejects.get("bad_index", 0) + 1
                        continue
                    question, answer = str(d.get("question", "")).strip(), str(d.get("answer", "")).strip()
                    reason = validate_item(question, answer, batch[n - 1], row["text"])
                    if reason:
                        rejects[reason] = rejects.get(reason, 0) + 1
                        continue
                    items.append(
                        {
                            "id": hashlib.sha1(f"{row['page_id']}|{question}".encode()).hexdigest()[:12],
                            "prompt": question,
                            "answer": answer,
                            "gold_url": row["url"],
                            "gold_quote": batch[n - 1],
                            "page_id": row["page_id"],
                            "family": row["family"],
                            "split": row["split"],
                        }
                    )
            logger.info("page %s: %d items so far, %d tokens", row["page_id"], len(items), client.total_tokens)
    except TokenBudgetSpent as e:
        logger.warning("stopping early: %s", e)
    before = len(items)
    items = drop_near_duplicates(items)
    rejects["near_duplicate"] = before - len(items)
    return items, rejects


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default="https://inference.baseten.co/v1")
    parser.add_argument("--model", default="openai/gpt-oss-120b")
    parser.add_argument("--api-key-env", default="BASETEN_API_KEY")
    parser.add_argument(
        "--max-total-tokens", type=int, required=True, help="stop once prompt+completion tokens pass this"
    )
    parser.add_argument("--per-page", type=int, default=6, help="candidate sentences sent per page")
    parser.add_argument("--max-pages", type=int, default=0, help="0 means every page")
    parser.add_argument("--split", choices=["train", "eval", "all"], default="all")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    log_file = args.out.with_name(f"questions-{dt.datetime.now():%Y%m%d-%H%M%S}.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file)],
    )
    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        logger.error("%s is not set", args.api_key_env)
        return 2
    rows = [json.loads(line) for line in args.corpus.read_text().splitlines() if line.strip()]
    if args.split != "all":
        rows = [r for r in rows if r["split"] == args.split]
    if args.max_pages:
        rows = rows[: args.max_pages]
    client = ChatClient(args.base_url, args.model, api_key, args.max_total_tokens)
    logger.info("start: %d pages, model=%s, token budget=%d", len(rows), args.model, args.max_total_tokens)
    items, rejects = generate(rows, client, args.per_page, args.seed)
    with args.out.open("w") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    logger.info(
        "done: %d items, rejects=%s, calls=%d, prompt_tokens=%d, completion_tokens=%d, log=%s",
        len(items),
        rejects,
        client.calls,
        client.prompt_tokens,
        client.completion_tokens,
        log_file,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
