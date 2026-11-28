"""Run scripts/train.sh on a Modal GPU.

The experiment config (configs/train.yaml by default, --config to pick another)
is the single source of hyperparameters, as on Vertex AI. This wrapper only adds `--output_dir /outputs/wav2vec-mos` (a later option wins
in HfArgumentParser), so checkpoints and the final model live on the
`wav2vec-mos-outputs` Modal Volume and survive the container. The HF cache
(base model, dataset, preprocessed `map` cache) lives on `wav2vec-mos-hf-cache`.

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

    # smoke test: 512/128 clips, 20 steps, no Hub push, no W&B, separate output dir
    # (the first run still downloads the whole dataset into the cache volume)
    uvx modal run scripts/modal_train.py --extra-args "--max_train_samples 512 \
        --max_eval_samples 128 --max_steps 20 --eval_steps 10 --save_steps 10 \
        --no_push_to_hub --report_to none --output_dir /outputs/smoke"

    # full run: --detach plus --no-wait. The command returns at once and nothing
    # in this terminal can cancel the run. (With --detach alone, Ctrl+C in the
    # waiting terminal still cancels the call.)
    uvx modal run --detach scripts/modal_train.py --no-wait

    # another config, and/or override any of its options
    uvx modal run --detach scripts/modal_train.py --no-wait --config configs/other.yaml
    uvx modal run --detach scripts/modal_train.py --no-wait --extra-args "--num_train_epochs 10"

    # resume after a timeout or failure, continuing the same W&B run
    uvx modal run --detach scripts/modal_train.py --no-wait \
        --extra-args "--resume_from_checkpoint /outputs/wav2vec-mos/checkpoint-1234" \
        --wandb-run-id <id from the W&B run URL>

    # logs, stop, results
    uvx modal app logs wav2vec-mos
    uvx modal app stop wav2vec-mos
    uvx modal volume ls wav2vec-mos-outputs wav2vec-mos
    uvx modal volume get wav2vec-mos-outputs wav2vec-mos ./outputs/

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
    cmd = [
        "bash",
        "scripts/train.sh",
        "--output_dir",
        f"{OUTPUTS}/wav2vec-mos",
        *shlex.split(extra_args),
    ]
    env = dict(os.environ, CONFIG=config)
    if wandb_run_id:
        env |= {"WANDB_RUN_ID": wandb_run_id, "WANDB_RESUME": "must"}
    print("Running:", shlex.join(cmd), flush=True)
    try:
        subprocess.run(cmd, cwd=REMOTE_ROOT, env=env, check=True)
    finally:
        # Also on failure (e.g. a Hub push error at the very end): keep the checkpoints.
        outputs.commit()
        cache.commit()


@app.local_entrypoint()
def main(
    config: str = "configs/train.yaml", extra_args: str = "", wandb_run_id: str = "", wait: bool = True
) -> None:
    if not (ROOT / config).is_file():
        raise SystemExit(f"No such config: {config} (paths are relative to the repository root)")
    if wait:
        # Streams logs; Ctrl+C here cancels the run, even with --detach.
        train.remote(config, extra_args, wandb_run_id)
        return
    # With --detach, a spawned call is not tied to this terminal at all.
    call = train.spawn(config, extra_args, wandb_run_id)
    print(f"Started {call.object_id}.")
    print("Logs: uvx modal app logs wav2vec-mos   Stop: uvx modal app stop wav2vec-mos")
