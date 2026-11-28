"""Run scripts/train.sh on Modal: features on CPU, then training on a GPU.

The experiment config (configs/train.yaml by default, --config to pick another)
is the single source of hyperparameters, as on Vertex AI. This wrapper only adds
two options (a later option wins in HfArgumentParser):

- `--output_dir /outputs/<name>`, where <name> is the last part of the config's
  output_dir: checkpoints and the final model live on the `wav2vec-mos-outputs`
  Modal Volume and survive the container.
- `--prepared_dir /cache/prepared/<config file name>`: audio features computed
  once by `--prepare-features` on CPUs (no GPU billed while decoding audio), loaded by
  every training run of that config. Changing the data settings of a config
  (dataset, revision, eval ids, ...) makes training refuse the old features.

The HF cache (base model, raw dataset) and the features live on `wav2vec-mos-hf-cache`.

One-time setup (from your own terminal):

    uvx modal setup

Secrets: the run needs HF_TOKEN and WANDB_API_KEY. By default they come from the
`bia-llms` secret of the burkimbia-project workspace (it also holds AWS keys,
unused here). In another workspace, list its secrets in MODAL_SECRETS, e.g.
MODAL_SECRETS=huggingface-secret,wandb-secret. Modal injects only the secrets a
function lists. The run stops before training if a key is missing.

Workspace: launch with MODAL_PROFILE=burkimbia-project (or activate that
profile once with `uvx modal profile activate burkimbia-project`).

Run from the repository root:

    # 1. features on CPU, once per config data settings (can also run detached)
    uvx modal run scripts/modal_train.py --config configs/moore-speech-corpus.yaml --prepare-features

    # 2. training on the GPU
    uvx modal run --detach scripts/modal_train.py --config configs/moore-speech-corpus.yaml --no-wait

    # smoke test: 512/128 clips, 20 steps, no Hub push, no W&B, separate output dir
    # (the first run still downloads the whole dataset into the cache volume)
    uvx modal run scripts/modal_train.py --extra-args "--max_train_samples 512 \
        --max_eval_samples 128 --max_steps 20 --eval_steps 10 --save_steps 10 \
        --no_push_to_hub --report_to none --output_dir /outputs/smoke"
    # (uses the prepared features if they exist; without them, add --prepared_dir ""
    # to the extra args to decode the subset on the GPU container instead)

    # full run: --detach plus --no-wait. The command returns at once and nothing
    # in this terminal can cancel the run. (With --detach alone, Ctrl+C in the
    # waiting terminal still cancels the call.)
    uvx modal run --detach scripts/modal_train.py --no-wait

    # another config, and/or override any of its options
    uvx modal run --detach scripts/modal_train.py --no-wait --config configs/other.yaml
    uvx modal run --detach scripts/modal_train.py --no-wait --extra-args "--num_train_epochs 10"

    # resume after a timeout or failure, continuing the same W&B run
    uvx modal run --detach scripts/modal_train.py --no-wait \
        --extra-args "--resume_from_checkpoint /outputs/<name>/checkpoint-1234" \
        --wandb-run-id <id from the W&B run URL>

    # logs, stop, results
    uvx modal app logs wav2vec-mos
    uvx modal app stop wav2vec-mos
    uvx modal volume ls wav2vec-mos-outputs <name>
    uvx modal volume get wav2vec-mos-outputs <name> ./outputs/

GPU type: set MODAL_GPU when launching (default A100-80GB), e.g.
MODAL_GPU=A100-40GB uvx modal run ... (lower --per_device_train_batch_size to fit).
"""

import os
import shlex
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = "/root/wav2vec-mos"
OUTPUTS = "/outputs"
CACHE = "/cache"

image = (
    modal.Image.debian_slim(python_version="3.12")
    # torchcodec decodes audio through the system FFmpeg libraries.
    .apt_install("ffmpeg")
    # Dependencies from uv.lock (frozen, CUDA torch from the cu128 index). The project
    # itself is added below, so code changes don't rebuild this layer.
    .uv_sync(uv_project_dir=str(ROOT), extra_options="--no-dev")
    .env(
        {
            "HF_HOME": f"{CACHE}/huggingface",
            "PYTHONPATH": f"{REMOTE_ROOT}/src",
            "PYTHONUNBUFFERED": "1",
            # train.sh's default launcher is `uv run`, which needs the project install.
            "WAV2VEC_MOS": "python -m wav2vec_mos",
        }
    )
    .add_local_dir(ROOT / "src", f"{REMOTE_ROOT}/src", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "scripts", f"{REMOTE_ROOT}/scripts", ignore=["*.py"])
    .add_local_dir(ROOT / "configs", f"{REMOTE_ROOT}/configs")
)

app = modal.App("wav2vec-mos", image=image)
outputs = modal.Volume.from_name("wav2vec-mos-outputs", create_if_missing=True)
cache = modal.Volume.from_name("wav2vec-mos-hf-cache", create_if_missing=True)
SECRETS = [
    modal.Secret.from_name(name.strip())
    for name in os.environ.get("MODAL_SECRETS", "bia-llms").split(",")
    if name.strip()
]
REQUIRED_KEYS = ["HF_TOKEN", "WANDB_API_KEY"]
PREPARE_CPUS = 32


def _prepared_dir(config: str) -> str:
    return f"{CACHE}/prepared/{Path(config).stem}"


def _output_dir(config: str) -> str:
    import yaml  # in the image, not necessarily in the local `modal` environment

    values = yaml.safe_load((Path(REMOTE_ROOT) / config).read_text()) or {}
    return f"{OUTPUTS}/{Path(values.get('output_dir', 'outputs/wav2vec-mos')).name}"


def _run(config: str, args: list[str], env_extra: dict | None = None) -> None:
    cmd = ["bash", "scripts/train.sh", *args]
    env = dict(os.environ, CONFIG=config, **(env_extra or {}))
    print("Running:", f"CONFIG={config}", shlex.join(cmd), flush=True)
    try:
        subprocess.run(cmd, cwd=REMOTE_ROOT, env=env, check=True)
    finally:
        # Also on failure (e.g. a Hub push error at the very end): keep what was written.
        outputs.commit()
        cache.commit()


@app.function(
    cpu=float(PREPARE_CPUS),
    memory=64 * 1024,
    volumes={OUTPUTS: outputs, CACHE: cache},
    secrets=SECRETS,
    timeout=8 * 60 * 60,
    retries=0,
)
def prepare(config: str, extra_args: str = "") -> None:
    # Temporary `map` files (~ the size of the features) go to the volume, not the
    # container disk; datasets deletes them when the process exits.
    tmp = Path(CACHE) / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    _run(
        config,
        [
            "--output_dir",
            _output_dir(config),
            "--prepared_dir",
            _prepared_dir(config),
            "--prepare_only",
            "--preprocessing_num_proc",
            str(PREPARE_CPUS),
            *shlex.split(extra_args),
        ],
        {"TMPDIR": str(tmp)},
    )


@app.function(
    gpu=os.environ.get("MODAL_GPU", "A100-80GB"),
    # train.sh uses 4 preprocessing processes and 4 dataloader workers.
    cpu=8.0,
    memory=64 * 1024,
    volumes={OUTPUTS: outputs, CACHE: cache},
    secrets=SECRETS,
    timeout=24 * 60 * 60,
    # A retry would restart training from step 0; resume from a checkpoint instead.
    retries=0,
)
def train(config: str, extra_args: str = "", wandb_run_id: str = "") -> None:
    missing = [key for key in REQUIRED_KEYS if not os.environ.get(key)]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)}: add them to a secret listed in MODAL_SECRETS")
    extra = shlex.split(extra_args)
    prepared = _prepared_dir(config)
    if "--prepared_dir" not in extra and not (Path(prepared) / "prepare.json").exists():
        raise SystemExit(
            f"No prepared features in {prepared}: run with --prepare-features first (CPU only), "
            "or add --prepared_dir '' to the extra args to decode audio on the GPU container"
        )
    env = {"WANDB_RUN_ID": wandb_run_id, "WANDB_RESUME": "must"} if wandb_run_id else {}
    _run(config, ["--output_dir", _output_dir(config), "--prepared_dir", prepared, *extra], env)


@app.local_entrypoint()
def main(
    config: str = "configs/train.yaml",
    extra_args: str = "",
    wandb_run_id: str = "",
    wait: bool = True,
    prepare_features: bool = False,
) -> None:
    if not (ROOT / config).is_file():
        raise SystemExit(f"No such config: {config} (paths are relative to the repository root)")
    if prepare_features:
        # CPU only: decode audio and compute features into the cache volume.
        if wait:
            prepare.remote(config, extra_args)
        else:
            print(f"Started {prepare.spawn(config, extra_args).object_id}.")
        return
    if wait:
        # Streams logs; Ctrl+C here cancels the run, even with --detach.
        train.remote(config, extra_args, wandb_run_id)
        return
    # With --detach, a spawned call is not tied to this terminal at all.
    call = train.spawn(config, extra_args, wandb_run_id)
    print(f"Started {call.object_id}.")
    print("Logs: uvx modal app logs wav2vec-mos   Stop: uvx modal app stop wav2vec-mos")
