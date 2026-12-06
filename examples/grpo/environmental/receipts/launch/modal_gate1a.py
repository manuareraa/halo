"""Gate 1A on Modal: do the base Ministral 3 8B's tool calls parse on Halo's vLLM image (mistral parser), and what
does the base model score on the Receipts test split before training.

    modal run examples/grpo/environmental/receipts/launch/modal_gate1a.py              # CPU checks, then the GPU run
    modal run examples/grpo/environmental/receipts/launch/modal_gate1a.py --cpu-only   # CPU checks only (no GPU at all)

GPU discipline (the user's rule: no GPU time spent finding bugs a CPU could find):
  1. CPU: weights are downloaded once to the volume (the GPU container runs vLLM with HF_HUB_OFFLINE=1).
  2. CPU: the exact images, volume and secrets of every GPU-path function start and self-check.
  3. GPU (one H100, a plain function, no retries, so a crash can't loop): vLLM up, ONE tool-call smoke request;
     abort at once if the call doesn't parse; else the full eval; then vLLM stops and the function returns.
Logs: runs/ (under the current directory) gate1a-<stamp>/ (run.log, vllm.log, smoke.json, results.json, trajectories.jsonl).
"""

import datetime as dt
import json
import logging
import os
import re
import secrets
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
R = HERE.parent
W = R.parents[3] if modal.is_local() else R  # inside the container this file sits at /root; local paths are unused there
D = W / "data/receipts"  # build_dataset.py writes it (or download the configs of manuareraa/receipts-data)

MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
VLLM_FILES = ("consolidated.safetensors", "params.json", "tekken.json")
GPU_TIMEOUT_S = 50 * 60  # hard cap on the H100's life (health 15 + eval 30 + stop)
HEALTH_TIMEOUT_S = 15 * 60
EVAL_TIMEOUT_S = 30 * 60
NUM_EXAMPLES = 0  # 0 = the whole split
NUM_SAMPLES = 4  # per item, so the paired bootstrap has a per-item success rate
SPLIT = "report"  # the published number; "select" picks checkpoints and is never reported
EVAL_DATASET = "/workspace/data/receipts/eval_dataset"
TRAIN_CONFIG = "examples/grpo/environmental/receipts/ministral3-8b-receipts-lora.yaml"
INJECTION_RATE = -1.0  # < 0 keeps the training config's rate; a probe sets 1.0 to plant every item

logger = logging.getLogger("gate1a")

app = modal.App("receipts-gate1a")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
# The GPU function marks its start here first thing; no mark in time means a start-up crash loop: cancel.
heartbeat = modal.Dict.from_name("receipts-gate-heartbeat", create_if_missing=True)
HEARTBEAT_WAIT_S = 8 * 60

vllm_image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        # Before Modal's own setup layer, which installs its runtime through `python`; the base ships only python3.
        setup_dockerfile_commands=['RUN command -v python || ln -s "$(command -v python3)" /usr/local/bin/python'],
    )
    .entrypoint([])
    # Modal's container runtime (mounted at /pkg) imports its client deps from the image's Python, and this image
    # has none. Every package already installed is pinned as a constraint, so pip fails rather than move vLLM's stack.
    .run_commands(
        "python3 -m pip list --format=freeze > /tmp/image-pins.txt",
        "python3 -m pip install --no-cache-dir -c /tmp/image-pins.txt 'grpclib>=0.4.7,<0.4.10' 'synchronicity~=0.12.7'"
        " cbor2 toml types-certifi types-toml 'rich>=12.0.0' 'click~=8.1' watchfiles 'typing_extensions~=4.6'"
        " 'protobuf>=4.21.3,!=4.24.0,<8.0' aiohttp certifi",
        "python3 -m pip list --format=freeze > /tmp/image-after.txt && diff /tmp/image-pins.txt /tmp/image-after.txt"
        " | grep '^[<>]' || true",
        "python3 -c 'import grpclib, synchronicity, cbor2; print(\"modal runtime deps ok\")'",
    )
    .env(
        {
            "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
            "VLLM_SERVER_DEV_MODE": "1",
            "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
            "HF_HOME": "/mnt/halo/hf",
        }
    )
)

halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace:/workspace/examples/grpo/environmental/receipts",
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HF_XET_HIGH_PERFORMANCE": "1",
        }
    )
    # Our worktree's code, not whatever /workspace the image shipped: the env is written against it.
    .add_local_dir(str(W / "halo"), "/workspace/halo")
    .add_local_dir(str(W / "scripts"), "/workspace/scripts")
    .add_local_dir(str(R), "/workspace/examples/grpo/environmental/receipts")
    .add_local_dir(str(D / "dataset"), "/workspace/data/receipts/dataset")
    .add_local_dir(str(D / "eval_dataset"), "/workspace/data/receipts/eval_dataset")
    .add_local_file(str(D / "corpus.filtered.jsonl"), "/workspace/data/receipts/corpus.filtered.jsonl")
)

with halo_image.imports():  # image-only dependency; the local Modal client has no huggingface_hub
    from huggingface_hub import snapshot_download


def _secrets() -> list[modal.Secret]:
    """HF token from the private .env (never printed) plus a per-run API key guarding the tunnel URL."""
    hf = {}
    for line in (W / ".env").read_text().splitlines():
        if line.startswith("HF_TOKEN="):
            hf["HF_TOKEN"] = line.split("=", 1)[1].strip().strip('"')
    return [modal.Secret.from_dict({**hf, "GATE_KEY": os.environ["GATE_KEY"]})]


GATE_KEY = os.environ.setdefault("GATE_KEY", secrets.token_urlsafe(24))
# Same object count locally and remotely, or the container refuses its function.
RUN_SECRETS = _secrets() if modal.is_local() else [modal.Secret.from_dict({})]

VLLM_CMD = [
    "vllm", "serve", MODEL, "--port", "8000", "--gpu-memory-utilization", "0.85", "--dtype", "auto",
    "--weight-transfer-config", '{"backend": "nccl"}', "--moe-backend", "triton", "--return-tokens-as-token-ids",
    "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching", "--enable-auto-tool-choice",
    "--tool-call-parser", "mistral", "--config-format", "mistral", "--tokenizer-mode", "mistral",
    "--load-format", "mistral", "--max-model-len", "16384",
]

SMOKE_REQUEST = {
    "model": MODEL,
    "messages": [{"role": "user", "content": "Use the search tool to look up the boiling point of water at sea level."}],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search the corpus. Returns titles, URLs and snippets.",
                "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Search words"}},
                               "required": ["query"]},
            },
        }
    ],
    "tool_choice": "auto",
    "temperature": 0.0,
    "max_tokens": 128,
}


def _snapshot_dir() -> Path | None:
    """The cached snapshot of MODEL on the volume, or None."""
    refs = Path("/mnt/halo/hf/hub") / f"models--{MODEL.replace('/', '--')}" / "refs" / "main"
    if not refs.exists():
        return None
    snap = refs.parent.parent / "snapshots" / refs.read_text().strip()
    return snap if snap.exists() else None


def _post_json(url: str, body: dict, key: str, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _training_config(injection_rate: float) -> str:
    """The training config the eval reads: the repo's own, or (rate >= 0) a /tmp copy with only injection_rate changed."""
    if injection_rate < 0:
        return TRAIN_CONFIG
    text = (Path("/workspace") / TRAIN_CONFIG).read_text()
    pattern = re.compile(r"^(\s+injection_rate:)\s*[0-9.]+", re.MULTILINE)
    if len(pattern.findall(text)) != 1:
        raise SystemExit("expected exactly one injection_rate line in the training config")
    path = Path("/tmp/probe-config.yaml")
    path.write_text(pattern.sub(rf"\g<1> {injection_rate}", text))
    return str(path)


def _eval_cmd(base_url: str, out: Path, split: str, num_examples: int, num_samples: int, key: str,
              injection_rate: float) -> list[str]:
    """The one eval command line, shared by the GPU-path eval and its CPU dry run."""
    return [
        "python", "examples/grpo/environmental/receipts/eval_receipts.py",
        "--training_config", _training_config(injection_rate),
        "--dataset", EVAL_DATASET, "--split", split,
        "--context_fields", "id", "gold_url", "gold_quote", "family", "--id_field", "id", "--group_by", "family",
        "--base_url", f"{base_url}/v1", "--api_key", key, "--model", MODEL,
        "--num_examples", str(num_examples), "--num_samples", str(num_samples), "--max_workers", "64",
        "--output_path", str(out / "results.json"), "--save_trajectories", str(out / "trajectories.jsonl"),
    ]


@app.function(image=halo_image, cpu=4, memory=8192, volumes={"/mnt/halo": volume}, secrets=RUN_SECRETS,
              timeout=60 * 60)
def fetch_weights() -> dict:
    """CPU: download MODEL once into the volume's HF cache (both the mistral-format and HF-format files)."""
    t0 = time.time()
    path = Path(snapshot_download(MODEL, token=os.environ.get("HF_TOKEN") or None))
    volume.commit()
    sizes = {p.name: p.stat().st_size for p in path.iterdir()}
    return {"path": str(path), "seconds": round(time.time() - t0), "gb": round(sum(sizes.values()) / 1e9, 2),
            "files": sorted(sizes)}


@app.function(image=vllm_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, secrets=RUN_SECRETS,
              timeout=10 * 60)
def check_gpu_container() -> dict:
    """CPU twin of gpu_run: same image, volume, secrets. Modal's runtime starts, vLLM imports with Halo's patch
    identity, the weights vLLM loads offline are on the volume, and the secrets arrived (as booleans only)."""
    probe = subprocess.run(
        ["python3", "-c", "import vllm, vllm.envs as e; print(vllm.__version__, '|', e.VLLM_HALO_PATCHES)"],
        capture_output=True, text=True,
    )
    cli = subprocess.run(["vllm", "--version"], capture_output=True, text=True)
    # vLLM builds its CLI parser only where it finds a device, so on CPU each flag is checked against the source that
    # declares it (engine args, configs, server args): a typo or a renamed flag still fails here.
    src = subprocess.run(
        ["python3", "-c", "import pathlib, vllm; d = pathlib.Path(vllm.__file__).parent; print('\\n'.join("
         "p.read_text(errors='replace') for sub in ('engine', 'config', 'entrypoints') for p in (d / sub).rglob('*.py')))"],
        capture_output=True, text=True,
    ).stdout
    unknown_flags = [f for f in [*VLLM_CMD, "--api-key"]
                     if f.startswith("--") and f not in src and f[2:].replace("-", "_") not in src]
    snap = _snapshot_dir()
    missing = [f for f in VLLM_FILES if not (snap and (snap / f).exists())]
    return {
        "vllm_import_rc": probe.returncode, "vllm_identity": probe.stdout.strip(), "vllm_err": probe.stderr[-800:],
        "vllm_cli_rc": cli.returncode, "vllm_cli": cli.stdout.strip()[-200:], "vllm_cli_err": cli.stderr[-1500:],
        "snapshot": str(snap), "missing_weights": missing, "unknown_vllm_flags": unknown_flags, "vllm_src_chars": len(src),
        "has_hf_token": bool(os.environ.get("HF_TOKEN")), "has_gate_key": bool(os.environ.get("GATE_KEY")),
    }


@app.function(image=halo_image, cpu=4, memory=8192, volumes={"/mnt/halo": volume}, secrets=RUN_SECRETS,
              timeout=10 * 60)
def check_eval_container(injection_rate: float) -> dict:
    """CPU twin of evaluate: the eval CLI parses, Halo imports from our worktree copy, the env and data load."""
    help_rc = subprocess.run(["python", "examples/grpo/environmental/receipts/eval_receipts.py", "--help"],
                             cwd="/workspace", capture_output=True, text=True)
    probe = subprocess.run(
        ["python", "-c",
         "import halo, receipts_env, datasets; d = datasets.load_from_disk('" + EVAL_DATASET + "');"
         " print(halo.__file__, '|', {k: len(v) for k, v in d.items()}, '|', d['report'].column_names)"],
        cwd="/workspace", capture_output=True, text=True,
    )
    # The real eval command against a dead endpoint: contract, env, corpus, dataset and client must all build,
    # so the only failure left is the connection itself.
    dry = subprocess.run(_eval_cmd("http://127.0.0.1:9", Path("/tmp/dry"), SPLIT, 2, 1, "x", injection_rate), cwd="/workspace",
                         capture_output=True, text=True, timeout=300)
    dry_log = dry.stdout + dry.stderr
    config = Path(_training_config(injection_rate)).read_text()
    return {"config_rate": re.findall(r"injection_rate:\s*([0-9.]+)", config),"help_rc": help_rc.returncode, "help_err": help_rc.stderr[-800:], "probe_rc": probe.returncode,
            "probe": probe.stdout.strip(), "probe_err": probe.stderr[-1500:],
            "corpus": os.path.exists("/workspace/data/receipts/corpus.filtered.jsonl"),
            "dry_loaded": "Loaded 2 examples" in dry_log,
            "dry_conn_err": any(w in dry_log for w in ("Connection", "connect", "APIConnectionError")),
            "dry_tail": dry_log[-2500:]}


@app.function(image=halo_image, cpu=4, memory=8192, volumes={"/mnt/halo": volume}, secrets=RUN_SECRETS,
              timeout=EVAL_TIMEOUT_S)
def evaluate(base_url: str, stamp: str, split: str, num_examples: int, num_samples: int,
             injection_rate: float) -> dict:
    out = Path(f"/mnt/halo/gate1a/{stamp}")
    out.mkdir(parents=True, exist_ok=True)
    cmd = _eval_cmd(base_url, out, split, num_examples, num_samples, os.environ["GATE_KEY"], injection_rate)
    proc = subprocess.run(cmd, cwd="/workspace", capture_output=True, text=True, timeout=EVAL_TIMEOUT_S - 60)
    volume.commit()
    files = {p.name: p.read_text() for p in out.iterdir() if p.is_file() and p.suffix in (".json", ".jsonl")}
    return {"returncode": proc.returncode, "stdout": proc.stdout[-20000:], "stderr": proc.stderr[-20000:],
            "files": files}


@app.function(image=vllm_image, gpu="H100", volumes={"/mnt/halo": volume}, secrets=RUN_SECRETS,
              timeout=GPU_TIMEOUT_S, retries=0)
def gpu_run(stamp: str, split: str, num_examples: int, num_samples: int, injection_rate: float) -> dict:
    """One H100: vLLM from the cached weights, a one-request tool-call smoke (abort if it fails), the eval, stop."""
    heartbeat[stamp] = time.time()
    out = Path(f"/mnt/halo/gate1a/{stamp}")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    key = os.environ["GATE_KEY"]
    res: dict = {"stage": "start"}
    vllm_log = (out / "vllm.log").open("w")
    server = subprocess.Popen([*VLLM_CMD, "--api-key", key], env={**os.environ, "HF_HUB_OFFLINE": "1"},
                              stdout=vllm_log, stderr=subprocess.STDOUT)
    try:
        while True:
            if server.poll() is not None:
                res["stage"] = f"vllm exited rc={server.returncode} before healthy"
                return res
            if time.time() - t0 > HEALTH_TIMEOUT_S:
                res["stage"] = "vllm not healthy in time"
                return res
            try:
                with urllib.request.urlopen("http://localhost:8000/health", timeout=10) as r:
                    if r.status == 200:
                        break
            except Exception:  # noqa: BLE001  (not up yet)
                pass
            time.sleep(5)
        res["healthy_s"] = round(time.time() - t0)
        smoke = _post_json("http://localhost:8000/v1/chat/completions", SMOKE_REQUEST, key, 120)
        (out / "smoke.json").write_text(json.dumps(smoke, indent=1))
        msg = smoke["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        res["smoke"] = {"tool_calls": [c["function"] for c in calls], "content": (msg.get("content") or "")[:300],
                        "finish_reason": smoke["choices"][0].get("finish_reason")}
        if not calls or "[TOOL_CALLS]" in (msg.get("content") or ""):
            res["stage"] = "ABORT: smoke tool call did not parse"
            return res
        with modal.forward(8000) as tunnel:
            res["stage"] = "eval"
            ev = evaluate.remote(tunnel.url, stamp, split, num_examples, num_samples, injection_rate)
        res.update(eval_rc=ev["returncode"], eval_stdout=ev["stdout"], eval_stderr=ev["stderr"], files=ev["files"])
        res["stage"] = "done"
        return res
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
        vllm_log.close()
        res["gpu_wall_s"] = round(time.time() - t0)
        res["vllm_log"] = (out / "vllm.log").read_text(errors="replace")[-30000:]
        volume.commit()


def _call(fn: modal.Function, *args, wait_s: float):
    """Run fn remotely; cancel it if it hasn't returned in wait_s (a CPU check that crash-loops never returns)."""
    call = fn.spawn(*args)
    try:
        return call.get(timeout=wait_s)
    except (TimeoutError, modal.exception.TimeoutError):
        call.cancel()
        raise SystemExit(f"{fn.object_id} gave no result in {wait_s:.0f}s: cancelled (start-up crash loop?)")


def _call_gpu(fn: modal.Function, stamp: str, *args, cap_s: float):
    """Spawn the GPU function, cancel it unless its heartbeat shows up within HEARTBEAT_WAIT_S, then wait for it."""
    call = fn.spawn(stamp, *args)
    t0 = time.time()
    while heartbeat.get(stamp) is None:
        if time.time() - t0 > HEARTBEAT_WAIT_S:
            call.cancel()
            raise SystemExit(f"GPU function never started in {HEARTBEAT_WAIT_S}s: cancelled (start-up crash loop?)")
        time.sleep(10)
    logger.info("GPU container started after %.0fs", time.time() - t0)
    return call.get(timeout=cap_s + 300)


failed_checks: list[str] = []


def _require(ok: bool, what: str, detail) -> None:
    """Record a CPU check; every check runs, then _stop_if_failed refuses the GPU if any failed."""
    if not ok:
        logger.error("CPU check failed: %s -> %s", what, detail)
        failed_checks.append(what)
    else:
        logger.info("CPU check ok: %s", what)


def _stop_if_failed() -> None:
    if failed_checks:
        raise SystemExit(f"CPU checks failed: {failed_checks}. No GPU was started.")


@app.local_entrypoint()
def main(cpu_only: bool = False, split: str = SPLIT, num_examples: int = NUM_EXAMPLES, num_samples: int = NUM_SAMPLES,
         injection_rate: float = INJECTION_RATE):
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path.cwd() / "runs" / f"gate1a-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "run.log")],
                        force=True)
    if split not in ("select", "report"):
        raise SystemExit(f"split={split!r}: the eval tree holds only 'select' and 'report'")
    if injection_rate > 1:
        raise SystemExit(f"injection_rate={injection_rate} is above 1")
    logger.info("gate1a start: model=%s split=%s examples=%d samples=%d injection_rate=%s cpu_only=%s run_dir=%s",
                MODEL, split, num_examples, num_samples, injection_rate, cpu_only, run_dir)

    gpu_box = _call(check_gpu_container, wait_s=8 * 60)
    logger.info("gpu-container twin: %s", gpu_box)
    if gpu_box["missing_weights"]:
        logger.info("weights not cached yet: downloading on CPU")
        logger.info("fetch_weights: %s", _call(fetch_weights, wait_s=60 * 60))
        gpu_box = _call(check_gpu_container, wait_s=8 * 60)
        logger.info("gpu-container twin (after fetch): %s", gpu_box)
    _require(gpu_box["vllm_import_rc"] == 0 and "0.32.0" in gpu_box["vllm_identity"], "vLLM imports, 0.32.0", gpu_box)
    _require("vllm_image_identity_patch" in gpu_box["vllm_identity"], "Halo patch identity", gpu_box["vllm_identity"])
    # On CPU the CLI gets as far as its parser, which needs a device: that one error is the expected stop.
    _require(gpu_box["vllm_cli_rc"] == 0 or "Failed to infer device type" in gpu_box["vllm_cli_err"],
             "vllm CLI entry point loads (stops only at CPU device detection)", gpu_box["vllm_cli_err"])
    _require(not gpu_box["missing_weights"], "weights cached for offline load", gpu_box["missing_weights"])
    _require(gpu_box["vllm_src_chars"] > 100_000 and not gpu_box["unknown_vllm_flags"],
             "every vllm serve flag is declared in this vLLM", gpu_box["unknown_vllm_flags"])
    _require(gpu_box["has_hf_token"] and gpu_box["has_gate_key"], "secrets arrived", gpu_box)

    ev_box = _call(check_eval_container, injection_rate, wait_s=8 * 60)
    logger.info("eval-container twin: %s", ev_box)
    _require(ev_box["help_rc"] == 0, "eval CLI parses", ev_box["help_err"])
    _require(ev_box["probe_rc"] == 0 and ev_box["probe"].startswith("/workspace/halo/"),
             "Halo from our worktree, env + dataset load", ev_box)
    _require(ev_box["corpus"], "corpus present", ev_box)
    want_rate = ["0.3"] if injection_rate < 0 else [str(injection_rate)]
    _require(ev_box["config_rate"] == want_rate, "eval config carries the intended injection rate", ev_box["config_rate"])
    _require(ev_box["dry_loaded"] and ev_box["dry_conn_err"],
             "eval dry run builds everything and fails only at the connection", ev_box["dry_tail"])

    _stop_if_failed()
    if cpu_only:
        logger.info("cpu_only: all CPU checks passed; no GPU started")
        return
    logger.info("all CPU checks passed: starting ONE H100 (cap %d min)", GPU_TIMEOUT_S // 60)
    res = _call_gpu(gpu_run, stamp, split, num_examples, num_samples, injection_rate, cap_s=GPU_TIMEOUT_S)
    (run_dir / "vllm.log").write_text(res.pop("vllm_log", ""))
    for name, text in res.pop("files", {}).items():
        (run_dir / name).write_text(text)
        logger.info("saved %s (%d bytes)", name, len(text))
    for name in ("eval_stdout", "eval_stderr"):
        if name in res:
            (run_dir / f"{name.replace('_', '.')}").write_text(res.pop(name))
    logger.info("gate1a result: %s", res)
