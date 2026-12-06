# Receipts writeup

DRAFT. This file is for working on the writeup text. The published version goes on the HF Space. Only the
frontier comparison section is written so far. The other headings are placeholders, written by hand later.

## What we did and why

_TODO_

## Method

_TODO_

## Results

_TODO: headline (.336 -> .766, 5 seeds), White Circle arm, BFCL check._

### How it compares with frontier models

We ran the same eval command on five hosted frontier models: report split, all 275 items, the training
config's sampling. Two settings differ. Each frontier row is 1 sample at seed 0, because these models are
expensive. Our checkpoints are 4 samples per item, averaged over seeds 0 to 4.

| Model | Access | Task success | Ours minus this row (95% CI) |
|---|---|---:|---:|
| GPT-6.2 Sol | closed, OpenRouter | .796 | -.028 [-.079, +.022] |
| **Ours: Ministral-3-8B + Receipts LoRA (full-40)** | 8B, open | **.766** | |
| DeepSeek-V4-Pro | open, Baseten | .716 | +.052 [.000, +.104] |
| Claude Fable 5.2 | closed, Anthropic API | .669 | +.099 [+.041, +.156] |
| Kimi-K3.1-Pro | open, Nebius Token Factory | .571 | +.197 [+.139, +.257] |
| GLM-5.4 | open, Baseten | .411 | +.357 [+.296, +.417] |
| Ministral-3-8B base | 8B, open | .336 | |

- **How the intervals are made:** an item-paired bootstrap that resamples the 275 items. It compares the
  full-40 eval run from Dec 5 (.768) with each frontier row (`compare_evals.py`).
- **What it shows:** after 40 GRPO steps, the 8B model is level with the best frontier model we tried, since
  the interval includes zero. It is clearly above the other four.

Task success by question family:

| Model | hurricanes | islands | lighthouses | operating systems |
|---|---:|---:|---:|---:|
| GPT-6.2 Sol | .719 | .817 | .810 | .829 |
| Ours (full-40) | .723 | .838 | .733 | .768 |
| DeepSeek-V4-Pro | .516 | .803 | .793 | .744 |
| Claude Fable 5.2 | .547 | .648 | .690 | .768 |
| Kimi-K3.1-Pro | .453 | .563 | .672 | .598 |
| GLM-5.4 | .359 | .465 | .431 | .390 |
| Base | .258 | .419 | .397 | .280 |

**Where frontier models are still better.** When they answer, their receipts are cleaner. GPT-6.2 Sol and
Fable never quoted text that wasn't on the page they cited, while full-40 still does that on 4.6% of
answered items. Our model's edge is that it finishes and gets the answer right:

- Only 0.4% of its episodes end without an answer. The frontier models leave between 0.7% (GPT-6.2 Sol) and
  11% of theirs unfinished.
- When it answers, it is right at least as often as any frontier model: 82 to 84% of answered items, against
  81% for GPT-6.2 Sol, 79% for DeepSeek-V4-Pro and 68 to 69% for Fable and Kimi. Only the gaps to Fable,
  Kimi and GLM are clear of noise.

The remaining fake quotes are the clearest next thing to train away.

**Caveats.**
- Frontier rows are 1 sample and 1 seed, so each has a standard error of about .024. The paired intervals
  above take the item-level noise into account.
- Claude Fable 5.2 went through a small OpenAI-style adapter set to
  effort medium and max_tokens 8000. Fable always thinks, and the thinking counts against the token cap, so
  1024 would cut answers off. Sampling fields were dropped because its API rejects them. It ran in two
  parts, items 1 to 100 and 101 to 275, which were merged with no overlap.
- GPT-6.2 Sol went through a local pacing proxy. The proxy spaces requests
  3.3 s apart and retries 429s. It does not change what the model sees or says.
- Generation errors were 0 in every row.
- Raw rows, per-family numbers and the paired reports are in [`competition/frontier/`](frontier/).
- To rerun a row, see [`examples/grpo/environmental/receipts/frontier/`](../examples/grpo/environmental/receipts/frontier/).
  It holds the Modal launcher (one command per row in its docstring), the Fable adapter, the pacing proxy,
  and the two helpers that split a row into parts and merge them back.

## How to reproduce

_TODO_

## Platforms used

_TODO. For the frontier rows: Baseten (DeepSeek-V4-Pro, GLM-5.4), Nebius Token Factory (Kimi-K3.1-Pro),
OpenRouter (GPT-6.2 Sol), Anthropic API (Claude Fable 5.2, our own key), and Modal CPU containers that ran
the eval client. Add the amounts here._

## Third-party materials

_TODO_

Team lead: @manuareraa
