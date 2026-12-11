# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): none (post-training track)
- Reference row (optimization tracks): none
- Best-use tracks: white-circle, modal, baseten, firecrawl
- Team lead: @manuareraa
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

We added a Halo environment, `examples/grpo/environmental/receipts`, where a research agent gets a search
tool and a page reader over a frozen 487-page web corpus. It must answer with a verbatim quote and the page
the quote came from. An episode counts only if the answer is right, the quote is on the cited page, and the
agent opened that page. We trained Ministral-3-8B on it with Halo's async multi-turn GRPO and a LoRA. A
three-arm ablation shows the reward hack a format-only reward teaches, and that White Circle's policy checks,
used as the only anti-hack reward term, prevent it.

## Result

Task success (fraction of episodes) on the 275-item held-out report split: **.336 → .766**, means over seeds
0 to 4, 4 samples per item, vLLM 0.32.0 on H100, max 8 turns. Paired bootstrap gain +.430 [+.387, +.473].

- Made-up citations (answers whose quote is on no page the model opened, or whose cited page it never opened):
  .384 → .044, 5-seed means. Quotes not word for word on the cited page: .219 → .041 (text on no corpus page at
  all: .204 → .024); real quotes from a cited page never opened: .166 → .004.
- Stricter success, where the quote must also be in a part of the page the model was shown (not only in a
  search snippet): .195 → .424, +.229 [+.183, +.274], 5 seeds (`regrade_shown_window.py`).
- Per seed: .3355 → .7609, .3291 → .7682, .3455 → .7682, .3264 → .7700, .3445 → .7627.
- Fresh items (282 questions, 4 new topics, 100 new pages, no overlap with any split): .301 → .786.
- Same pages, 300 questions written by a different model (Mistral Large 4): .271 → .776; on the 215 not near
  any gpt-oss question, .253 → .761.
- Base with an engineered prompt: .565 on report (.601 on fresh), against .766 (.786) for full-40, so
  training adds about 20 points beyond prompting. Both with the engineered prompt: .565 → .778.
- 113 report items whose gold page no select item uses: .322 → .694.
- White Circle arm (wc-40): .740. Naive-reward arm (naive-60): .002, the reward hack.
- Other checkpoints: full-20 .656, full-60 .766.
- General checks: BFCL v4 non-live .8179 → .8471, IFEval .588 → .625, MMLU .684 → .666, GSM8K .834 → .806.

## How to reproduce

```bash
bash examples/grpo/environmental/receipts/run_train.sh
```

2 × H100 (trainer on one, vLLM on the other), about 150 minutes. It trains on the same 60-step schedule as the
shipped adapter and stops after the step-40 checkpoint (`checkpoint-40`). Start the rollout server first: the vLLM
line is in the header of `run_train.sh`, and the script expects the repo at `/workspace`. The eval command in `submission.yaml`
downloads the pinned eval data, serves the checkpoint on one GPU if no server is set, and scores 3 seeds
(32 minutes for the trained model and 58 for the base model on one H100, from a fresh container); `SET=fresh` or `SET=fresh-mistral` scores the two fresh-item sets the same way, and `make_fresh.sh` writes new fresh items with your own model and key, then scores them. The writeup's "How to reproduce" covers both.

## What it builds on

Nothing beyond Halo and the base model (`builds_on` is empty). The corpus pages (Wikipedia and US government
sites) and the benchmarks we used are listed in the writeup's third-party materials section.

## Limits

- The grader checks that the quote is on a page the agent opened, not that it was in the window shown, so a
  quote copied from a search snippet of an opened page still counts. Regraded so that the quote must be in a
  shown window, full-40 scores .424 against base .195 over 5 seeds (+.229 [+.183, +.274]).
- The full arm ran on two training seeds: seed 42 (shipped) .766, seed 1 .718 (base .336); other arms ran once. About 10 to 17% of gold answers are noisy.
- MMLU drops about 2 points; GSM8K drops .028 (interval includes zero). White Circle doubles step time.
- Both fresh sets come from one crawl of 100 pages; the second set's questions are written by Mistral Large 4,
  not the training generator.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @manuareraa, 2026-12-04
