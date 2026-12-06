"""Run the unchanged eval script, but drop the first EVAL_SKIP rows of the dataset split first.

Used only to finish a frontier row in two parts (first N items, then the rest) without paying twice for the first N.
The eval takes the first --num_examples rows in dataset order (no shuffle), so parts [0:N] and [N:] together are exactly
the full split. Usage: python frontier_skip_shim.py <eval_script.py> <eval args...>   (env EVAL_SKIP=N)
"""

import os
import runpy
import sys

import halo.entrypoints.generic_env_eval as g

SKIP = int(os.environ.get("EVAL_SKIP", "0"))
_orig = g.load_dataset_split


def _skipped(*a, **k):
    split = _orig(*a, **k)
    print(f"frontier_skip_shim: dropping first {SKIP} of {len(split)} rows", flush=True)
    return split.select(range(SKIP, len(split)))


g.load_dataset_split = _skipped
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
