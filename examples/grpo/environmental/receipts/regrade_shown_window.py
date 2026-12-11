"""Stricter regrade of saved Receipts trajectories: a success also needs its quote inside the windows of the cited
page that the model opened (``open_page`` outputs), not only somewhere on that page.

    python regrade_shown_window.py BASE.jsonl OTHER.jsonl ...   # first file is the baseline for paired gaps
"""

import argparse
import ast
import json
import logging
import random
from collections import defaultdict
from pathlib import Path

from grading import canonical_url
from quotes import is_verbatim, parse_cited_answer

logger = logging.getLogger(__name__)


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


def item_scores(path: Path) -> dict[str, tuple[float, float]]:
    """Item id -> (graded success, strict success), each averaged over its samples; unfinished counts as 0."""
    samples: dict[str, list[tuple[float, float]]] = defaultdict(list)
    with path.open() as f:
        for line in f:
            episode = json.loads(line)
            if episode.get("type") != "episode":
                continue
            info = episode["info"]
            graded = info["receipts_outcome"]["outcome/solve_rate"] if info.get("completed") else 0.0
            samples[episode["id"]].append((graded, strict_success(episode)))
    return {i: (sum(g for g, _ in s) / len(s), sum(t for _, t in s) / len(s)) for i, s in samples.items()}


def paired_interval(diffs: list[float], draws: int = 10000) -> tuple[float, float]:
    rng = random.Random(0)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws)]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trajectories", nargs="+", type=Path)
    paths = parser.parse_args().trajectories
    base = item_scores(paths[0])
    for path in paths:
        scores = base if path == paths[0] else item_scores(path)
        graded = sum(g for g, _ in scores.values()) / len(scores)
        strict = sum(s for _, s in scores.values()) / len(scores)
        line = f"{path.parent.name:16s} items={len(scores)} graded={graded:.3f} shown-window={strict:.3f}"
        if path != paths[0]:
            if set(scores) != set(base):
                raise ValueError(f"{path} covers different items than {paths[0]}; paired gaps need the same items")
            diffs = [scores[i][1] - base[i][1] for i in base]
            low, high = paired_interval(diffs)
            line += f"  strict minus {paths[0].parent.name}: {sum(diffs) / len(diffs):+.3f} [{low:+.3f}, {high:+.3f}]"
        logger.info(line)


if __name__ == "__main__":
    main()
