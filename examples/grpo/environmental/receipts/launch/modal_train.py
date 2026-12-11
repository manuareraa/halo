"""Gate 1B on Modal: a 2-step environmental GRPO run of Receipts on Ministral 3 8B, trainer and vLLM in ONE container.

Why one container: Modal's container-to-container network (i6pn) is IPv6-only and Halo's weight sync takes IPv4
only, so the documented two-container layout cannot form its NCCL group on Modal. This image is Halo's trainer image
plus vLLM 0.32.0 in its own venv (/opt/vllm-venv), patched exactly as Dockerfile.vllm patches the release image,
so /server_info carries the same identity and patch list. GPU 1 serves, GPU 0 trains; they meet on loopback.

    modal run examples/grpo/environmental/receipts/launch/modal_train.py::main --cpu-only      # CPU twin checks only, no GPU
    modal run examples/grpo/environmental/receipts/launch/modal_train.py::main --max-steps 2   # CPU checks, then 2 x H100
    modal run --detach examples/grpo/environmental/receipts/launch/modal_train.py::main --max-steps 60 --long \
        --config ministral3-8b-receipts-naive-lora.yaml                          # a training run, adapters saved
    modal run --detach examples/grpo/environmental/receipts/launch/modal_train.py::main --max-steps 60 --long \
        --seed 1 --stop-at-step 40     # another training seed of full-40: same schedule, stops after step 40

GPU discipline: the CPU twin (same image, volume, secrets) must pass first: vLLM venv identity, Halo from our
worktree, the training config parsed with the run's exact overrides, dataset and cached weights (both formats; the
GPU run is HF_HUB_OFFLINE=1). The GPU function has no retries and stops both processes the moment either dies.

Logs: runs/ (under the current directory) gate1b-<stamp>/ (run.log, train.log, vllm.log); no secrets.
"""

import datetime as dt
import logging
import os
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
TRAIN_TIMEOUT_S = 50 * 60  # hard cap on the 2 x H100 container's life
LONG_TIMEOUT_S = 330 * 60  # a 60-step run is ~3.5 h at ~200 s a step; this caps one at ~$45
LONG_SAVE_STEPS = 20
DEFAULT_CONFIG = "ministral3-8b-receipts-lora.yaml"
HEALTH_TIMEOUT_S = 15 * 60
HF_FILES = ("consolidated.safetensors", "params.json", "tekken.json", "config.json", "model.safetensors.index.json")
VENV = "/opt/vllm-venv"
PINS = HERE / "vllm-image-pins.txt"  # pip freeze of public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0, minus the CUDA/torch wheels (another index; vllm pins torch)
VLLM_PATCHES = (
    "vllm_topp_split_guard_patch.py vllm_layerwise_reload_patch.py vllm_weight_transfer_reinit_patch.py "
    "vllm_reasoning_forced_end_patch.py vllm_thinking_budget_completion_patch.py vllm_image_identity_patch.py "
    "sitecustomize.py"
)
NCCL_SO = f"{VENV}/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2"
COMMON_NCCL = {"NCCL_DEBUG": "WARN", "NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket", "NCCL_SOCKET_IFNAME": "lo"}

logger = logging.getLogger("gate1b")

app = modal.App("receipts-gate1b")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
# The GPU function marks its start here first thing; no mark in time means a start-up crash loop: cancel.
heartbeat = modal.Dict.from_name("receipts-gate-heartbeat", create_if_missing=True)
HEARTBEAT_WAIT_S = 8 * 60

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .add_local_dir(str(W / "docker"), "/opt/halo-docker", copy=True)
    .add_local_file(str(W / "uv.lock"), "/opt/halo-docker/uv.lock", copy=True)
    # Every version the working vLLM image ships (gate 1A), so the venv resolves to that stack and not today's PyPI:
    # an unpinned install took mistral-common 1.13.1, whose grammar API vLLM 0.32.0 calls wrongly (gate 1B, 400s).
    .add_local_file(str(PINS), "/opt/vllm-image-pins.txt", copy=True)
    .run_commands(
        f"uv venv {VENV} --python 3.12 --seed",
        f"uv pip install --python {VENV}/bin/python 'vllm==0.32.0' --torch-backend cu130 -c /opt/vllm-image-pins.txt",
        "mkdir -p /opt/halo && cp /opt/halo-docker/engine_source_patch.py /opt/halo-docker/vllm/patches/patch_vllm_source.py"
        f" /opt/halo/ && {VENV}/bin/python /opt/halo/patch_vllm_source.py",
        f"mkdir -p /opt/vllm_patches && cd /opt/halo-docker/vllm/patches && cp {VLLM_PATCHES} /opt/vllm_patches/",
        f"NCCL_V=$({VENV}/bin/python /opt/halo-docker/nccl_pin.py /opt/halo-docker/uv.lock)"
        f" && uv pip install --python {VENV}/bin/python \"nvidia-nccl-cu13==$NCCL_V\" --no-deps && test -f {NCCL_SO}",
        "mkdir -p /opt/nccl_compat/halo/weight_sync/transport && touch /opt/nccl_compat/halo/__init__.py"
        " /opt/nccl_compat/halo/weight_sync/__init__.py /opt/nccl_compat/halo/weight_sync/transport/__init__.py"
        " && echo 'from vllm.distributed.device_communicators.pynccl_wrapper import *'"
        " > /opt/nccl_compat/halo/weight_sync/transport/nccl_library.py",
        f"VLLM_NCCL_SO_PATH={NCCL_SO} {VENV}/bin/python /opt/halo-docker/nccl_pin.py /opt/halo-docker/uv.lock --verify",
        f"cd /tmp && PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat {VENV}/bin/python /opt/halo-docker/vllm/parity/check.py"
        " /opt/halo-docker/vllm/parity",
        f"cd /tmp && PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat VLLM_USE_V2_MODEL_RUNNER=1 VLLM_SERVER_DEV_MODE=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=0"
        f" VLLM_NCCL_SO_PATH={NCCL_SO}"
        f" {VENV}/bin/python /opt/halo-docker/vllm/verify_image.py release 0.32.0",
    )
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_XET_HIGH_PERFORMANCE": "1",
        }
    )
    # Our worktree's code, not whatever /workspace the image shipped: the env is written against it.
    .add_local_dir(str(W / "halo"), "/workspace/halo")
    .add_local_dir(str(W / "scripts"), "/workspace/scripts")
    .add_local_dir(str(R), "/workspace/examples/grpo/environmental/receipts")
    .add_local_dir(str(D / "dataset"), "/workspace/data/receipts/dataset")
    .add_local_file(str(D / "corpus.filtered.jsonl"), "/workspace/data/receipts/corpus.filtered.jsonl")
    .add_local_dir(str(W / "tests/cpu/environments"), "/workspace/tests/cpu/environments",
                   ignore=lambda p: not p.name.startswith("test_receipts_"))
)


SECRET_KEYS = ("HF_TOKEN", "WHITECIRCLE_API_KEY")


def _run_secret() -> modal.Secret:
    """HF token and White Circle key from the private .env, never printed."""
    found = {}
    for line in (W / ".env").read_text().splitlines():
        key, _, value = line.partition("=")
        if key.strip() in SECRET_KEYS:
            found[key.strip()] = value.strip().strip('"')
    return modal.Secret.from_dict(found)


# Same object count locally and remotely, or the container refuses its function.
RUN_SECRETS = [_run_secret()] if modal.is_local() else [modal.Secret.from_dict({})]


def _train_args(config: str, long: bool) -> list[str]:
    """The trainer's argv after the script: a gate saves nothing; a long run saves adapters and evals every 20 steps."""
    saving = (["--save_strategy=steps", f"--save_steps={LONG_SAVE_STEPS}", f"--eval_steps={LONG_SAVE_STEPS}"] if long
              else ["--save_strategy=no"])
    return [f"examples/grpo/environmental/receipts/{config}", *saving, "--rollout_server_url=http://localhost:8000"]


TRAIN_ENV = {"PYTHONPATH": "/workspace:/workspace/examples/grpo/environmental/receipts", "HF_HUB_OFFLINE": "1"}
PARSE_CHECK = """
import sys
from trl import GRPOConfig
from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
p = HaloArgumentParser((EnvironmentalGRPOScriptArguments, EnvironmentConfig, AsyncRolloutConfig, GRPOConfig,
                        ModelArguments, ParallelismArguments))
out = p.parse_dict(p.load_values(sys.argv[1:]))
print("parsed", type(out[0]).__name__, out[1].environment_type, out[3].max_steps, out[3].num_generations,
      out[3].output_dir)
"""


def _vllm_env() -> dict:
    return {
        **os.environ,
        **COMMON_NCCL,
        "CUDA_VISIBLE_DEVICES": "1",
        "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
        "VLLM_NCCL_SO_PATH": NCCL_SO,
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_SERVER_DEV_MODE": "1",
        "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
        "NCCL_P2P_LEVEL": "NVL",
        "HF_HUB_OFFLINE": "1",
    }


VLLM_CMD = [
    f"{VENV}/bin/vllm", "serve", MODEL, "--port", "8000", "--gpu-memory-utilization", "0.85", "--dtype", "auto",
    "--weight-transfer-config", '{"backend": "nccl"}', "--moe-backend", "triton", "--return-tokens-as-token-ids",
    "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching", "--enable-auto-tool-choice",
    "--tool-call-parser", "mistral", "--config-format", "mistral", "--tokenizer-mode", "mistral",
    "--load-format", "mistral", "--max-model-len", "16384",
]


def _snapshot_dir() -> Path | None:
    """The cached snapshot of MODEL on the volume, or None."""
    refs = Path("/mnt/halo/hf/hub") / f"models--{MODEL.replace('/', '--')}" / "refs" / "main"
    if not refs.exists():
        return None
    snap = refs.parent.parent / "snapshots" / refs.read_text().strip()
    return snap if snap.exists() else None


def _stop(proc: subprocess.Popen, grace_s: int = 60) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            proc.kill()


def _versions(freeze: str) -> dict[str, str]:
    """name -> version from `pip freeze` text, names normalised (case, - vs _)."""
    out = {}
    for line in freeze.splitlines():
        if "==" in line and " @ " not in line:
            name, version = line.split("==", 1)
            out[name.strip().lower().replace("_", "-")] = version.strip()
    return out


@app.function(image=image, cpu=4, memory=16384, volumes={"/mnt/halo": volume}, secrets=RUN_SECRETS, timeout=20 * 60)
def check_train_container(max_steps: int, config: str = DEFAULT_CONFIG, long: bool = False) -> dict:
    """CPU twin of train: same image, volume, secrets. Returns each check's outcome; main decides."""
    train_args = _train_args(config, long)
    vllm_probe = subprocess.run(
        [f"{VENV}/bin/python", "-c", "import glob, os, vllm, vllm.envs as e; print(vllm.__version__, e.VLLM_HALO_PATCHES,"
               " [os.path.basename(f) for f in glob.glob(os.path.dirname(vllm.__file__) + '/_C*.so')])"],
        env=_vllm_env(), capture_output=True, text=True,
    )
    halo_probe = subprocess.run(
        ["python", "-c", "import halo, torch, receipts_env, datasets; d = datasets.load_from_disk("
         "'/workspace/data/receipts/dataset'); print(halo.__file__, torch.__version__, {k: len(v) for k, v in d.items()})"],
        env={**os.environ, **TRAIN_ENV}, capture_output=True, text=True, cwd="/workspace",
    )
    # bf16=false only here: TrainingArguments refuses bf16 on a CPU-only box; every other key is the run's own.
    parse = subprocess.run(
        ["python", "-c", PARSE_CHECK, *train_args, f"--max_steps={max_steps}", "--output_dir=/tmp/parse-check",
         "--bf16=false"],
        env={**os.environ, **TRAIN_ENV}, capture_output=True, text=True, cwd="/workspace",
    )
    # The trainer loads the HF-format repo offline: every file of the repo must be on the volume, and the config and
    # processor must load through Halo's own loader with the network off.
    listing = subprocess.run(
        ["python", "-c", f"from huggingface_hub import HfApi; print('\\n'.join(HfApi().list_repo_files('{MODEL}')))"],
        capture_output=True, text=True,
    )
    offline = subprocess.run(
        ["python", "-c", f"from transformers import AutoConfig; from halo.model_loading.tokenizer_setup import "
         f"load_processing_class; c = AutoConfig.from_pretrained('{MODEL}'); pc = load_processing_class('{MODEL}');"
         f" print(type(c).__name__, type(pc).__name__)"],
        env={**os.environ, **TRAIN_ENV}, capture_output=True, text=True, cwd="/workspace",
    )
    # Model-level refusals the trainer only raises after loading weights on the GPU (try 3 died on one), checked here
    # from the config alone: packing refuses a family whose attention reads a token's row index.
    model_rules = subprocess.run(
        ["python", "-c", f"import yaml; from transformers import AutoConfig; from halo.models.moe.family_specs import "
         f"attention_reads_row_positions; y = yaml.safe_load(open('{train_args[0]}')); "
         f"c = AutoConfig.from_pretrained('{MODEL}'); "
         f"assert not (y.get('packed_microbatch_tokens') and attention_reads_row_positions(c)), "
         f"'packed_microbatch_tokens is set but this model reads row positions: the trainer will refuse it'"],
        env={**os.environ, **TRAIN_ENV}, capture_output=True, text=True, cwd="/workspace",
    )
    # The env built from the config's own environment_kwargs, as each Ray actor builds it.
    env_build = subprocess.run(
        ["python", "-c", f"import yaml, receipts_env; y = yaml.safe_load(open('{train_args[0]}')); "
         f"e = receipts_env.ReceiptsEnvironment(**y['environment_kwargs'], max_turns=y['max_turns'], "
         f"reward_terms=y.get('rewards')); "
         f"wc = [t.name for t in e.reward_terms if t.source == 'whitecircle']; "
         f"__import__('whitecircle') if wc else None; "
         f"assert not wc or __import__('os').environ.get('WHITECIRCLE_API_KEY'), 'WHITECIRCLE_API_KEY unset'; "
         f"print(e.receipt_check, e.penalties, e.unfinished_penalty, e.planter.rate, 'whitecircle terms:', wc)"],
        env={**os.environ, **TRAIN_ENV}, capture_output=True, text=True, cwd="/workspace",
    )
    # The env's own tests, in the image (the host has no torch): the env test steps episodes through Halo's code.
    env_tests = subprocess.run(
        ["python", "-m", "pytest", "--noconftest", "-q", "-p", "no:cacheprovider", "-o", "markers=cpu",
         "tests/cpu/environments/"],
        env={**os.environ, **TRAIN_ENV}, capture_output=True, text=True, cwd="/workspace",
    )
    freeze = subprocess.run(["uv", "pip", "freeze", "--python", f"{VENV}/bin/python"], capture_output=True, text=True)
    want, have = _versions(Path("/opt/vllm-image-pins.txt").read_text()), _versions(freeze.stdout)
    snap = _snapshot_dir()
    repo_files = [f for f in listing.stdout.split() if not f.startswith(".")]
    return {
        "repo_files_rc": listing.returncode, "repo_files": len(repo_files),
        "missing_repo_files": [f for f in repo_files if not (snap and (snap / f).exists())],
        "env_build_rc": env_build.returncode, "env_build": env_build.stdout.strip()[-300:],
        "env_build_err": env_build.stderr[-1500:],
        "env_tests_rc": env_tests.returncode, "env_tests": env_tests.stdout[-1500:],
        "model_rules_rc": model_rules.returncode, "model_rules_err": model_rules.stderr[-800:],
        "offline_rc": offline.returncode, "offline": offline.stdout.strip()[-300:], "offline_err": offline.stderr[-1500:],
        "vllm_rc": vllm_probe.returncode, "vllm": vllm_probe.stdout.strip(), "vllm_err": vllm_probe.stderr[-800:],
        "halo_rc": halo_probe.returncode, "halo": halo_probe.stdout.strip(), "halo_err": halo_probe.stderr[-1500:],
        "parse_rc": parse.returncode, "parse": parse.stdout.strip()[-500:], "parse_err": parse.stderr[-2500:],
        "freeze_rc": freeze.returncode, "pins": len(want),
        "pin_mismatch": sorted(f"{k} {want[k]}!={have[k]}" for k in want.keys() & have.keys() if want[k] != have[k]),
        "missing_weights": [f for f in HF_FILES if not (snap and (snap / f).exists())],
        "has_hf_token": bool(os.environ.get("HF_TOKEN")),
    }


def _serve_and_train(stamp: str, max_steps: int, train_args: list[str], cap_s: int, out_name: str,
                     stop_at_step: int = 0) -> dict:
    """2 x H100: vLLM on GPU 1 from the cached weights, then the trainer on GPU 0; either dying stops both.

    stop_at_step > 0 stops the trainer once that step's checkpoint is complete (trainer_state.json is written last):
    the run keeps max_steps' learning-rate schedule but pays only for the steps it needs."""
    heartbeat[stamp] = time.time()
    out = Path(f"/mnt/halo/gate1b/{stamp}")
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("hf/datasets", "checkpoints"):
        Path("/mnt/halo", sub).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res: dict = {"stage": "start"}
    vllm_log = (out / "vllm.log").open("w")
    train_log = (out / "train.log").open("w")
    server = subprocess.Popen(VLLM_CMD, env=_vllm_env(), stdout=vllm_log, stderr=subprocess.STDOUT, cwd="/tmp")
    trainer = None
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
        ckpt_dir = Path(f"/mnt/halo/checkpoints/{out_name}-{stamp}")
        cmd = ["torchrun", "--nproc_per_node=1", "examples/grpo/environmental/receipts/train_receipts.py", *train_args,
               f"--max_steps={max_steps}", f"--output_dir={ckpt_dir}"]
        trainer = subprocess.Popen(cmd, env={**os.environ, **COMMON_NCCL, **TRAIN_ENV, "CUDA_VISIBLE_DEVICES": "0"},
                                   cwd="/workspace", stdout=train_log, stderr=subprocess.STDOUT)
        res["stage"] = "training"
        while trainer.poll() is None:
            if server.poll() is not None:
                res["stage"] = f"vllm died mid-training rc={server.returncode}"
                return res
            if time.time() - t0 > cap_s - 180:
                res["stage"] = "training hit the time cap"
                return res
            if stop_at_step and (ckpt_dir / f"checkpoint-{stop_at_step}" / "trainer_state.json").exists():
                time.sleep(30)  # let the save finish its last writes
                res["stage"] = f"done: stopped after the step-{stop_at_step} checkpoint"
                res["checkpoint"] = str(ckpt_dir / f"checkpoint-{stop_at_step}")
                return res
            time.sleep(10)
        res["train_rc"] = trainer.returncode
        res["stage"] = "done" if trainer.returncode == 0 else "trainer failed"
        return res
    finally:
        if trainer is not None:
            _stop(trainer)
        _stop(server)
        vllm_log.close()
        train_log.close()
        res["gpu_wall_s"] = round(time.time() - t0)
        volume.commit()
        res["logs"] = {p.name: p.read_text(errors="replace")[-200000:] for p in out.iterdir() if p.suffix == ".log"}


GPU_KW = dict(image=image, gpu="H100:2", cpu=16, memory=131072, volumes={"/mnt/halo": volume}, secrets=RUN_SECRETS,
              retries=0)


@app.function(**GPU_KW, timeout=TRAIN_TIMEOUT_S)
def train(stamp: str, max_steps: int, config: str = DEFAULT_CONFIG) -> dict:
    """A gate run: nothing saved, capped at TRAIN_TIMEOUT_S."""
    return _serve_and_train(stamp, max_steps, _train_args(config, False), TRAIN_TIMEOUT_S, "gate1b")


@app.function(**GPU_KW, timeout=LONG_TIMEOUT_S)
def train_long(stamp: str, max_steps: int, config: str = DEFAULT_CONFIG, seed: int = -1, stop_at_step: int = 0) -> dict:
    """A training run: adapters and evals every LONG_SAVE_STEPS steps, capped at LONG_TIMEOUT_S."""
    args = _train_args(config, True) + ([f"--seed={seed}"] if seed >= 0 else [])
    name = Path(config).stem + (f"-seed{seed}" if seed >= 0 else "")
    return _serve_and_train(stamp, max_steps, args, LONG_TIMEOUT_S, name, stop_at_step)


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
def main(max_steps: int = 2, cpu_only: bool = False, config: str = DEFAULT_CONFIG, long: bool = False, seed: int = -1,
         stop_at_step: int = 0):
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path.cwd() / "runs" / f"gate1b-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "run.log")],
                        force=True)
    logger.info("gate1b start: max_steps=%d cpu_only=%s config=%s long=%s seed=%d stop_at_step=%d run_dir=%s", max_steps,
                cpu_only, config, long, seed, stop_at_step, run_dir)
    if (seed >= 0 or stop_at_step) and not long:
        raise SystemExit("--seed and --stop-at-step apply to --long runs only")
    if stop_at_step and (stop_at_step % LONG_SAVE_STEPS or stop_at_step >= max_steps):
        raise SystemExit(f"--stop-at-step must be a multiple of {LONG_SAVE_STEPS} below --max-steps")
    box = _call(check_train_container, max_steps, config, long, wait_s=15 * 60)
    logger.info("train-container twin: %s", box)
    _require(box["vllm_rc"] == 0 and box["vllm"].startswith("0.32.0") and "vllm_image_identity_patch" in box["vllm"],
             "venv vLLM 0.32.0 with Halo's patch identity", box["vllm_err"])
    _require(box["halo_rc"] == 0 and box["halo"].startswith("/workspace/halo/"), "Halo from our worktree + dataset",
             box["halo_err"])
    _require(box["parse_rc"] == 0, "training config parses with the run's overrides", box["parse_err"])
    _require(not box["missing_weights"], "weights cached (run gate1a's CPU stage first)", box["missing_weights"])
    _require(box["has_hf_token"], "HF token arrived", box)
    _require(box["repo_files_rc"] == 0 and box["repo_files"] > 5 and not box["missing_repo_files"],
             "every model repo file cached for the offline trainer", box["missing_repo_files"])
    _require(box["offline_rc"] == 0, "config + processor load offline through Halo's loader", box["offline_err"])
    _require(box["env_build_rc"] == 0, f"env builds from the config: {box['env_build']}", box["env_build_err"])
    _require(box["env_tests_rc"] == 0, "receipts tests pass in the image", box["env_tests"])
    _require(box["model_rules_rc"] == 0, "config passes the trainer's model-level refusals", box["model_rules_err"])
    _require(box["freeze_rc"] == 0 and box["pins"] > 150 and not box["pin_mismatch"],
             "venv package versions match the working vLLM image", box["pin_mismatch"])
    _stop_if_failed()
    if cpu_only:
        logger.info("cpu_only: all CPU checks passed; no GPU started")
        return
    fn, cap_s = (train_long, LONG_TIMEOUT_S) if long else (train, TRAIN_TIMEOUT_S)
    logger.info("all CPU checks passed: starting 2 x H100 (cap %d min)", cap_s // 60)
    extra = (seed, stop_at_step) if long else ()
    res = _call_gpu(fn, stamp, max_steps, config, *extra, cap_s=cap_s)
    for name, text in res.pop("logs", {}).items():
        (run_dir / name).write_text(text)
        logger.info("saved %s (%d bytes)", name, len(text))
    logger.info("gate1b result: %s", res)
