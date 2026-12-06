"""Evaluate a served model on Receipts: registers the ``receipts`` environment, then runs the stock env eval.

Takes every flag ``scripts/environments/inference/eval_env.py`` takes. Launch from the repo root with this directory
and the root on ``PYTHONPATH``, as for training:

    PYTHONPATH=$PWD:$PWD/examples/grpo/environmental/receipts python \
        examples/grpo/environmental/receipts/eval_receipts.py \
        --training_config examples/grpo/environmental/receipts/ministral3-8b-receipts-lora.yaml \
        --dataset data/receipts/eval_dataset --split report --context_fields id gold_url gold_quote family \
        --id_field id --group_by family --base_url http://localhost:8000/v1 \
        --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --num_samples 4 --seed 0

The ``report`` split (275 items) is the held-out score; ``select`` (100 items, also ``dataset``'s ``test``) is only
for choosing checkpoints.
"""

import receipts_env  # noqa: F401  (registers "receipts")

from scripts.environments.inference.eval_env import main

if __name__ == "__main__":
    main()
