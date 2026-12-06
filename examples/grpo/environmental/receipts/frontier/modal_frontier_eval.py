"""Frontier comparison rows: finetune.eval_command from competition/submission.yaml, unchanged except 1 sample per item
and seed 0, pointed at a hosted model instead of a local vLLM. The eval client runs CPU-only on Modal.

Export the provider's key first (BASETEN_API_KEY, NEBIUS_API_KEY, OPENROUTER_API_KEY or ANTHROPIC_EVAL_KEY), then from
the repo root, one model per run:

    modal run examples/grpo/environmental/receipts/frontier/modal_frontier_eval.py --only deepseek-v4-pro --provider baseten --workers 3
    modal run examples/grpo/environmental/receipts/frontier/modal_frontier_eval.py --only glm-5.4 --provider baseten --workers 3
    modal run examples/grpo/environmental/receipts/frontier/modal_frontier_eval.py --only kimi-k3.1-pro-nebius --provider nebius
    modal run examples/grpo/environmental/receipts/frontier/modal_frontier_eval.py --only gpt-6.2-sol-or --provider openrouter-paced
    modal run examples/grpo/environmental/receipts/frontier/modal_frontier_eval.py --only claude-fable-5.2 --provider anthropic

--smoke runs 2 items. --num-examples N runs the first N items (0 = all 275); --skip N drops the first N first, and
merge_frontier_parts.py joins the parts. Outputs: runs/frontier-eval-<stamp>/<name>/{results.json,trajectories.jsonl,
run.log} under the current directory. Only the provider keys and HF_TOKEN are sent (as Modal secrets); none is printed.
"""

import datetime as dt
import json
import os
import shlex
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
R = HERE.parent
W = R.parents[3] if modal.is_local() else R  # inside the container this file sits at /root; local paths are unused there
DATA_REPO = "manuareraa/receipts-data"
PROVIDERS = {  # name -> (OpenAI-compatible base URL, local env var holding its key)
    "baseten": ("https://inference.baseten.co/v1", "BASETEN_API_KEY"),
    "nebius": ("https://api.tokenfactory.nebius.com/v1", "NEBIUS_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "anthropic": ("http://127.0.0.1:8787/v1", "ANTHROPIC_EVAL_KEY"),  # via anthropic_openai_adapter.py
    "openrouter-paced": ("http://127.0.0.1:8788/v1", "OPENROUTER_API_KEY"),  # via rate_limit_proxy.py
}

MODELS = {  # row name -> model id at its provider
    "deepseek-v4-pro": "deepseek-ai/DeepSeek-V4-Pro-0813",  # baseten
    "glm-5.4": "zai-org/GLM-5.4",  # baseten
    "kimi-k3.1-pro-nebius": "moonshotai/Kimi-K3.1-Pro",  # nebius
    "gpt-6.2-sol-or": "openai/gpt-6.2-sol",  # openrouter-paced
    "claude-fable-5.2": "claude-fable-5-2",  # anthropic
}

EVAL_COMMAND = (
    "python examples/grpo/environmental/receipts/eval_receipts.py"
    " --training_config examples/grpo/environmental/receipts/ministral3-8b-receipts-lora.yaml"
    f" --env_kwargs '{{\"corpus_path\": \"hf://datasets/{DATA_REPO}/corpus.filtered.jsonl\"}}'"
    f" --dataset {DATA_REPO} --config eval --split report"
    " --context_fields id gold_url gold_quote family --id_field id --group_by family"
    " --num_examples 0 --num_samples 4 --max_workers 64"
)

app = modal.App("receipts-frontier-eval")
SECRETS = [modal.Secret.from_dict({**{f"KEY_{n.upper().replace('-', '_')}": os.environ.get(e, "") for n, (_, e) in PROVIDERS.items()},
                                   "HF_TOKEN": os.environ.get("HF_TOKEN", "")})]

halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .pip_install("anthropic")
    .env({"PYTHONPATH": "/workspace:/workspace/examples/grpo/environmental/receipts", "HF_HOME": "/tmp/hf",
          "TMPDIR": "/tmp", "HALO_DATA_ROOT": "/tmp"})
    .add_local_dir(str(W / "halo"), "/workspace/halo")
    .add_local_dir(str(W / "scripts"), "/workspace/scripts")
    .add_local_dir(str(R), "/workspace/examples/grpo/environmental/receipts")
    .add_local_file(str(HERE / "anthropic_openai_adapter.py"), "/workspace/anthropic_openai_adapter.py")
    .add_local_file(str(HERE / "frontier_skip_shim.py"), "/workspace/frontier_skip_shim.py")
    .add_local_file(str(HERE / "rate_limit_proxy.py"), "/workspace/rate_limit_proxy.py")
)


@app.function(image=halo_image, cpu=4, memory=8192, secrets=SECRETS, timeout=90 * 60)
def run_one(name: str, model: str, num_examples: int, workers: int, extra_body: str, provider: str = "baseten",
            skip: int = 0) -> dict:
    out = Path("/tmp/out")
    out.mkdir(parents=True, exist_ok=True)
    os.environ["OPENAI_API_KEY"] = os.environ.get(f"KEY_{provider.upper().replace('-', '_')}", "")
    adapter = None
    if provider in ("anthropic", "openrouter-paced"):  # local helper server in front of the real API
        import time
        import urllib.request
        if provider == "anthropic":  # OpenAI-style adapter over the Anthropic SDK
            adapter = subprocess.Popen(["python", "/workspace/anthropic_openai_adapter.py"],
                                       env={**os.environ, "ANTHROPIC_API_KEY": os.environ["OPENAI_API_KEY"],
                                            "ADAPTER_MODEL": model})
        else:  # pacing + 429-retry pass-through proxy
            adapter = subprocess.Popen(["python", "/workspace/rate_limit_proxy.py"],
                                       env={**os.environ, "PROXY_UPSTREAM": PROVIDERS["openrouter"][0]})
        probe = PROVIDERS[provider][0] + "/models"
        for _ in range(60):
            try:
                urllib.request.urlopen(urllib.request.Request(probe, headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}), timeout=10)
                break
            except Exception:
                time.sleep(1)
    cmd = shlex.split(EVAL_COMMAND) + ["--base_url", PROVIDERS[provider][0], "--model", model, "--seed", "0",
                                       "--output_path", str(out / "results.json"),
                                       "--save_trajectories", str(out / "trajectories.jsonl")]
    cmd[cmd.index("--num_examples") + 1] = str(num_examples)
    cmd[cmd.index("--num_samples") + 1] = "1"
    cmd[cmd.index("--max_workers") + 1] = str(workers)
    env = {**os.environ, "HALO_EVAL_EXTRA_BODY": extra_body} if extra_body else dict(os.environ)
    if skip:  # drop the first `skip` rows (finish a row in two parts); see frontier_skip_shim.py
        cmd = ["python", "/workspace/frontier_skip_shim.py"] + cmd[1:]
        env["EVAL_SKIP"] = str(skip)
    p = subprocess.run(cmd, cwd="/workspace", capture_output=True, text=True, env=env, timeout=85 * 60)
    if adapter:
        adapter.terminate()
        adapter.wait(timeout=10)
    files = {f.name: f.read_text() for f in out.iterdir() if f.is_file()}
    log = p.stdout + p.stderr
    for k in [v for n, v in os.environ.items() if n.startswith("KEY_") and v]:
        log = log.replace(k, "<key>")
    return {"name": name, "rc": p.returncode, "log": log[-60000:], "files": files}


@app.local_entrypoint()
def main(smoke: bool = False, only: str = "", extra_body: str = "", workers: int = 16, provider: str = "baseten",
         num_examples: int = 0, skip: int = 0):
    assert os.environ.get(PROVIDERS[provider][1]), f"{PROVIDERS[provider][1]} not set"
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    root = Path.cwd() / "runs" / f"frontier-eval-{'smoke-' if smoke else ''}{f'skip{skip}-' if skip else ''}{stamp}"
    names = [n for n in MODELS if not only or n in only.split(",")]
    args = [(n, MODELS[n], 2 if smoke else num_examples, 4 if smoke else workers, extra_body, provider, skip) for n in names]
    for r in run_one.starmap(args, return_exceptions=True):
        if isinstance(r, Exception):
            print("ERROR", repr(r)[:500])
            continue
        d = root / r["name"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.log").write_text(r["log"])
        for fn, txt in r["files"].items():
            (d / fn).write_text(txt)
        score = None
        if "results.json" in r["files"]:
            try:
                score = json.loads(r["files"]["results.json"]).get("metrics", {})
            except Exception:
                pass
        print(r["name"], "rc", r["rc"], "metrics", json.dumps(score)[:400] if score else None)
    print("out:", root)
