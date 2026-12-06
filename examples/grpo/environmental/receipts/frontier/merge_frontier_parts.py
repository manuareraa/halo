"""Merge the parts of a frontier row that was run in pieces (first N items, then --skip N) into one full row.

    python examples/grpo/environmental/receipts/frontier/merge_frontier_parts.py OUT_DIR PART_DIR [PART_DIR ...]

Checks the parts share no item id, concatenates results.json, trajectories.jsonl and any anthropic_usage.jsonl in order,
and prints overall and per-family success@1 / mean reward plus generation errors.
"""
import collections
import json
import sys
from pathlib import Path

out, parts = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
out.mkdir(parents=True, exist_ok=True)
items, seen = [], set()
for p in parts:
    for it in json.loads((p / "results.json").read_text()):
        assert it["id"] not in seen, f"duplicate id {it['id']} in {p}"
        seen.add(it["id"])
        items.append(it)
(out / "results.json").write_text(json.dumps(items))
for fn in ("trajectories.jsonl", "anthropic_usage.jsonl"):
    chunks = [(p / fn).read_text() for p in parts if (p / fn).exists()]
    if chunks:
        (out / fn).write_text("".join(c if c.endswith("\n") or not c else c + "\n" for c in chunks))
(out / "PARTS.txt").write_text("\n".join(str(p) for p in parts) + "\n")
S = [(it["group"], s) for it in items for s in it["samples"]]
n = len(S)
succ = sum(bool(s["success"]) for _, s in S) / n
rew = sum(s["reward"] or 0 for _, s in S) / n
err = sum(1 for _, s in S if s.get("generation_error"))
fam = collections.defaultdict(list)
for g, s in S:
    fam[g].append(bool(s["success"]))
print(f"items={len(items)} samples={n} success@1={succ:.3f} mean_reward={rew:.3f} generation_errors={err}")
print({g: round(sum(v) / len(v), 3) for g, v in fam.items()})
