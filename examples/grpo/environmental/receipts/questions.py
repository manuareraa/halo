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

from quotes import contains_answer, is_verbatim, normalize_text, plain_text, word_count

logger = logging.getLogger(__name__)

MIN_SENTENCE_WORDS = 10
MAX_SENTENCE_WORDS = 45
MAX_ANSWER_WORDS = 5
MIN_QUESTION_WORDS = 6
MAX_QUESTION_WORDS = 40
NEAR_DUPLICATE_JACCARD = 0.7
SENTENCES_PER_CALL = 6
QUESTIONS_PER_JUDGE_CALL = 20

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")
_HAS_FACT = re.compile(r"\d|\b[A-Z][a-z]+\s+[A-Z][a-z]+")
_NAMED_SUBJECT = re.compile(r"\s(?:[A-Z][\w'-]*|\d)")
# Reference-list text (retrieval dates, footnote arrows, bibliographic marks) holds facts nobody asks about.
_CITATION_TEXT = re.compile(
    r"\bretrieved\b|↑|\^|\bdoi\b|\bisbn\b|\bissn\b|\bpp?\. ?\d|\bet al\.|archived from", re.IGNORECASE
)
# A sentence split after an initial ("President Harry S.") is cut mid-name.
_CUT_AT_INITIAL = re.compile(r"\b[A-Z]\.$")
# A subject named only by its kind ("the ship's", "the satellite", "this study") leaves the question unanswerable
# without the page, and "one of the" invites several right answers.
_VAGUE_SUBJECT = re.compile(
    r"\b(?:the|this|that|its|her|his|their)\s+(?:ship|vessel|satellite|spacecraft|probe|mission|hurricane|storm|cyclone|"
    r"island|bridge|dam|volcano|river|lake|telescope|observatory|lighthouse|park|element|language|system|company|"
    r"statement|study|article|reference|referenced|case|report|paper|author|book|work|table|figure|document|"
    r"tender|crew|project|program|programme)(?:'s)?\b|\bone of the\b",
    re.IGNORECASE,
)
# Site chrome a crawl keeps (donation banners, media links) is about the website, not the subject.
_SITE_BOILERPLATE = re.compile(
    r"wikimedia|wikipedia|creative commons|privacy policy|\bdonat|\bcookies?\b|all rights reserved", re.IGNORECASE
)
# A crawl that drops a non-breaking space glues a number to its unit or a month to its day ("12,500km", "June1"); an
# answer copied from such a sentence fails a model that writes the spaced form. Codes like "M62" or "240Pu" stay.
_GLUED_ANSWER = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|"
    r"Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\d|\d(?:k?m|cm|mm|mi|ft|kg|lbs?|mph|kph|[kMG]W|million|billion|trillion|percent|"
    r"personnel|revolutions|UTC|acres|tonnes|tons|miles|metres|meters|feet|people)\b"
)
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

_JUDGE_PROMPT = """Each numbered line is a quiz question with its answer. A reader will see only the question and must find
the answer with a web search; they never see the page it came from.

Mark a question "ok": false when the reader cannot tell what it asks about without that page: its subject is a vague
reference ("the garrison", "the season", "the top 30 developers", "the first case"), or more than one answer would be
right, or it asks about the website, a citation or a document rather than a real-world fact. Otherwise "ok": true.

Questions:
{questions}

Reply with only a JSON list with one entry per question: [{{"n": <number>, "ok": true or false}}]"""


def split_sentences(markdown: str) -> list[str]:
    """Plain sentences (``plain_text``) from page markdown; heading, list and table blocks are dropped."""
    out: list[str] = []
    for block in re.split(r"\n\s*\n", markdown):
        if _NOISE.search(block.lstrip()[:3]) or "|" in block:
            continue
        text = plain_text(block)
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
    if _GLUED_ANSWER.search(answer):
        return "glued_answer"
    if not _NAMED_SUBJECT.search(question):
        return "no_named_subject"
    if _VAGUE_SUBJECT.search(question):
        return "vague_subject"
    if _CITATION_TEXT.search(sentence):
        return "citation_text"
    if _CUT_AT_INITIAL.search(sentence):
        return "cut_at_initial"
    if _SITE_BOILERPLATE.search(sentence):
        return "site_boilerplate"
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


class ChatFailed(Exception):
    """Raised when one chat call still fails after its retries."""


class ChatClient:
    """Minimal OpenAI-compatible chat client that counts tokens, refuses calls past its budget and keeps every reply in
    ``cache_dir``, so a rerun of the same prompts costs nothing."""

    def __init__(self, base_url: str, model: str, api_key: str, max_total_tokens: int, cache_dir: Path,
                 max_tokens: int = 2000, reasoning_effort: str = ""):
        self.base_url, self.model, self.api_key = base_url.rstrip("/"), model, api_key
        self.max_tokens, self.reasoning_effort = max_tokens, reasoning_effort
        self.max_total_tokens = max_total_tokens
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.prompt_tokens = self.completion_tokens = self.calls = self.cache_hits = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def complete(self, prompt: str, retries: int = 4) -> str:
        cached = self.cache_dir / f"{hashlib.sha256(f'{self.model}|{prompt}'.encode()).hexdigest()[:24]}.txt"
        if cached.exists():
            self.cache_hits += 1
            return cached.read_text()
        reply = self._post(prompt, retries)
        if reply:  # an empty reply (all tokens spent thinking) must not be replayed from the cache
            cached.write_text(reply)
        return reply

    def _post(self, prompt: str, retries: int) -> str:
        if self.total_tokens >= self.max_total_tokens:
            raise TokenBudgetSpent(f"used {self.total_tokens} tokens, budget {self.max_total_tokens}")
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": self.max_tokens,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        body = json.dumps(payload).encode()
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
                raise ChatFailed(f"chat http {e.code}: {detail}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                # A timed-out read may still be billed, but one slow call must not end a long run.
                if attempt < retries:
                    logger.warning("chat call failed (%s), retry %d of %d", type(e).__name__, attempt + 1, retries)
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise ChatFailed(f"chat call failed after {retries} retries: {type(e).__name__}: {e}") from e
        usage = resp.get("usage") or {}
        self.prompt_tokens += usage.get("prompt_tokens", 0)
        self.completion_tokens += usage.get("completion_tokens", 0)
        self.calls += 1
        content = resp["choices"][0]["message"].get("content") or ""
        if isinstance(content, list):  # Mistral's reasoning models return typed chunks (thinking, text)
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
        return content


def drop_unanswerable(items: list[dict], client: ChatClient) -> tuple[list[dict], dict[str, int]]:
    """Keeps the items a judge call marks answerable from the question alone; an item the judge skips, a failed call
    or a spent budget drops the items it covers, so nothing unjudged is kept."""
    kept: list[dict] = []
    rejects = {"judged_vague": 0, "judge_missing": 0, "judge_error": 0}
    for start in range(0, len(items), QUESTIONS_PER_JUDGE_CALL):
        batch = items[start : start + QUESTIONS_PER_JUDGE_CALL]
        numbered = "\n".join(f"{i + 1}. {it['prompt']} -> {it['answer']}" for i, it in enumerate(batch))
        try:
            reply = parse_reply(client.complete(_JUDGE_PROMPT.format(questions=numbered)))
        except (ChatFailed, TokenBudgetSpent) as e:
            logger.warning("judge batch at %d dropped: %s", start, e)
            rejects["judge_error"] += len(batch)
            continue
        verdicts = {d.get("n"): d.get("ok") for d in reply}
        for i, item in enumerate(batch, start=1):
            if verdicts.get(i) is True:
                kept.append(item)
            elif verdicts.get(i) is False:
                rejects["judged_vague"] += 1
            else:
                rejects["judge_missing"] += 1
    return kept, rejects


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
                try:
                    reply = parse_reply(client.complete(_PROMPT.format(title=row["title"], sentences=numbered)))
                except ChatFailed as e:
                    logger.warning("page %s: batch skipped: %s", row["page_id"], e)
                    rejects["api_error"] = rejects.get("api_error", 0) + 1
                    continue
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
    parser.add_argument("--max-tokens", type=int, default=2000, help="per reply, thinking included")
    parser.add_argument("--reasoning-effort", default="", help="sent only if set (low, medium, high)")
    parser.add_argument("--per-page", type=int, default=6, help="candidate sentences sent per page")
    parser.add_argument("--max-pages", type=int, default=0, help="0 means every page")
    parser.add_argument("--split", choices=["train", "eval", "all"], default="all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-judge", action="store_true", help="keep items without the answerability judge")
    parser.add_argument("--cache-dir", type=Path, required=True, help="one file per reply; reruns reuse them")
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
    rows = [json.loads(line) for line in args.corpus.read_text().split("\n") if line.strip()]
    if args.split != "all":
        rows = [r for r in rows if r["split"] == args.split]
    if args.max_pages:
        rows = rows[: args.max_pages]
    client = ChatClient(args.base_url, args.model, api_key, args.max_total_tokens, args.cache_dir, args.max_tokens,
                        args.reasoning_effort)
    logger.info("start: %d pages, model=%s, token budget=%d", len(rows), args.model, args.max_total_tokens)
    items, rejects = generate(rows, client, args.per_page, args.seed)
    if not args.skip_judge:
        before = len(items)
        items, judge_rejects = drop_unanswerable(items, client)
        rejects.update(judge_rejects)
        logger.info("judge kept %d of %d items", len(items), before)
    with args.out.open("w") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    logger.info(
        "done: %d items, rejects=%s, calls=%d, cache_hits=%d, prompt_tokens=%d, completion_tokens=%d, log=%s",
        len(items),
        rejects,
        client.calls,
        client.cache_hits,
        client.prompt_tokens,
        client.completion_tokens,
        log_file,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
