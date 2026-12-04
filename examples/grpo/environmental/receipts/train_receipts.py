"""Environmental GRPO on Receipts: registers the ``receipts`` environment, then runs the stock training script.

Launch from the repo root with this directory and the root on ``PYTHONPATH``, since each Ray actor imports the
environment's modules by name and inherits that path from the launch:

    PYTHONPATH=$PWD:$PWD/examples/grpo/environmental/receipts torchrun --nproc_per_node=1 \
        examples/grpo/environmental/receipts/train_receipts.py <config.yaml>
"""

import os
from pathlib import Path

import receipts_env  # noqa: F401  (registers "receipts")

from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

ENV_DIR = Path(__file__).resolve().parent


def reject_missing_actor_path() -> None:
    """Raise unless this directory is on ``PYTHONPATH``: torchrun puts it on the driver's ``sys.path`` alone, and an
    actor without it fails the rollout pool's start only after the model has loaded."""
    entries = {Path(p).resolve() for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p}
    if ENV_DIR not in entries:
        raise SystemExit(
            f"Put {ENV_DIR} on PYTHONPATH (see this script's docstring) so Ray actors import receipts_env."
        )


if __name__ == "__main__":
    reject_missing_actor_path()
    with_distributed_teardown(main)()
