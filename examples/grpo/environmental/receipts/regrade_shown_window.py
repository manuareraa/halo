"""Stricter regrade of saved Receipts trajectories: a success also needs its quote inside the windows of the cited
page that the model opened (``open_page`` outputs), not only somewhere on that page. With ``--corpus`` it also splits
made-up citations into quotes that are on the cited page (the page was never opened) and quotes that are not.

    python regrade_shown_window.py [--corpus corpus.jsonl] BASE OTHER ...   # first arm is the baseline
"""

import argparse
import ast
import json
import logging
import random
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

from grading import canonical_url
from quotes import is_verbatim, parse_cited_answer

logger = logging.getLogger(__name__)

SCORES = ("graded", "strict", "made_up", "made_up_on_page", "made_up_off_page")


def _tool_calls(message: dict) -> list[dict]:
    calls = message.get("tool_calls") or []
    return ast.literal_eval(calls) if isinstance(calls, str) else calls


def shown_windows(episode: dict) -> dict[str, str]:
    """Canonical URL -> the opened windows of that page, joined in page order."""
    pages: dict[int | str, int] = {}
    shown: dict[str, dict[int, str]] = defaultdict(dict)
    for message in episode["messages"]:
        for call in _tool_calls(message):
            pages[call["id"]] = int(json.loads(call["function"]["arguments"] or "{}").get("page", 1) or 1)
        if message["role"] == "tool" and message.get("name") == "open_page":
            head, _, body = message["content"].partition("\n\n")
            if " (page " in head:
                shown[canonical_url(head.split(" (page ")[0])][pages.get(message.get("tool_call_id"), 1)] = body
    return {url: " ".join(windows[k] for k in sorted(windows)) for url, windows in shown.items()}


def strict_success(episode: dict) -> float:
    info = episode["info"]
    if not info.get("completed") or info["receipts_outcome"]["outcome/solve_rate"] < 1:
        return 0.0
    cited = parse_cited_answer(info["final_response"])
    text = shown_windows(episode).get(canonical_url(cited.source))
    return 1.0 if text is not None and is_verbatim(cited.quote, text) else 0.0


def episode_scores(episode: dict, pages: dict[str, str]) -> dict[str, float]:
    """One episode's scores; the made-up keys exist only for a finished episode, as in ``compare_evals``."""
    info = episode["info"]
    if not info.get("completed"):
        return {"graded": 0.0, "strict": 0.0}
    outcome = info["receipts_outcome"]
    made_up = max(outcome["outcome/fake_quote"], outcome["outcome/unopened_citation"])
    scores = {"graded": outcome["outcome/solve_rate"], "strict": strict_success(episode), "made_up": made_up}
    if pages:
        cited = parse_cited_answer(info["final_response"])
        page = pages.get(canonical_url(cited.source), "")
        on_page = bool(cited.quote) and is_verbatim(cited.quote, page)
        scores["made_up_on_page"] = made_up * on_page
        scores["made_up_off_page"] = made_up * (not on_page)
    return scores


def _episodes(path: Path) -> Iterator[tuple[str, dict]]:
    """(item id, episode) from a trajectories ``.jsonl``, an eval ``results.json``, or a folder of either."""
    if path.is_dir():
        # An arm folder may hold both an eval's results.json and its trajectories.jsonl (the same episodes):
        # read the results.json files if there are any, else the trajectories, never both.
        files = sorted(path.rglob("results.json")) or sorted(path.rglob("trajectories.jsonl"))
        if not files:
            raise FileNotFoundError(f"{path} holds no results.json or trajectories.jsonl")
        for file in files:
            yield from _episodes(file)
    elif path.suffix == ".jsonl":
        with path.open() as f:
            for line in f:
                episode = json.loads(line)
                if episode.get("type") == "episode":
                    yield str(episode["id"]), episode
    else:
        for row in json.loads(path.read_text()):
            for sample in row["samples"]:
                yield str(row["id"]), sample["trajectory"]


def item_scores(path: Path, pages: dict[str, str] | None = None) -> dict[str, dict[str, float]]:
    """Item id -> each score averaged over the item's samples (all seeds pooled); unfinished counts as unsolved."""
    samples: dict[str, list[dict[str, float]]] = defaultdict(list)
    for item, episode in _episodes(path):
        samples[item].append(episode_scores(episode, pages or {}))
    items = {}
    for item, rows in samples.items():
        items[item] = {}
        for name in SCORES:
            values = [r[name] for r in rows if name in r]
            if values:
                items[item][name] = sum(values) / len(values)
    return items


def paired_interval(diffs: list[float], draws: int = 10000) -> tuple[float, float]:
    rng = random.Random(0)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws)]


def _mean(items: dict[str, dict[str, float]], name: str, ids: set[str]) -> float:
    values = [items[i][name] for i in ids if name in items[i]]
    return sum(values) / len(values) if values else float("nan")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("arms", nargs="+", type=Path, help="trajectories.jsonl, results.json, or a folder of seeds")
    parser.add_argument("--corpus", type=Path, help="corpus .jsonl, to split made-up citations by the cited page")
    args = parser.parse_args()
    pages = {}
    if args.corpus:
        with args.corpus.open() as f:
            pages = {canonical_url(row["url"]): row["text"] for row in map(json.loads, f)}
    names = [p.name if p.is_dir() else p.parent.name for p in args.arms]
    arms = [item_scores(path, pages) for path in args.arms]
    base = arms[0]
    for path, scores in zip(args.arms[1:], arms[1:], strict=True):
        if set(scores) != set(base):
            raise ValueError(f"{path} covers different items than {args.arms[0]}; paired gaps need the same items")
    # Made-up rates are per answered episode, so like compare_evals they average over the items every arm answered.
    answered = set.intersection(*({i for i, s in scores.items() if "made_up" in s} for scores in arms))
    for name, scores in zip(names, arms, strict=True):
        line = f"{name:16s} items={len(scores)} " + " ".join(
            f"{s}={_mean(scores, s, answered if s.startswith('made_up') else set(scores)):.3f}" for s in SCORES
        )
        if scores is not base:
            diffs = [scores[i]["strict"] - base[i]["strict"] for i in base]
            low, high = paired_interval(diffs)
            line += f"  strict minus {names[0]}: {sum(diffs) / len(diffs):+.3f} [{low:+.3f}, {high:+.3f}]"
        logger.info(line)


if __name__ == "__main__":
    main()
