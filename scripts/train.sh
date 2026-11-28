#!/usr/bin/env bash
# Train with an experiment config; extra options override its values:
#   scripts/train.sh --num_train_epochs 10
#   CONFIG=configs/other.yaml scripts/train.sh
set -euo pipefail

# How to start the CLI. Default: the project venv (Docker image, local checkout).
# scripts/modal_train.py sets WAV2VEC_MOS="python -m wav2vec_mos", since Modal's
# image has the dependencies but not the project's entry point.
read -ra launcher <<< "${WAV2VEC_MOS:-uv run --no-sync wav2vec-mos}"

"${launcher[@]}" train "${CONFIG:-configs/train.yaml}" "$@"
