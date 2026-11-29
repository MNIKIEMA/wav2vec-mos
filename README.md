# wav2vec-mos

Wav2Vec2-BERT 2.0 CTC fine-tuning and inference for Moore (Mooré) ASR.
Fine-tunes `facebook/w2v-bert-2.0` on a Hugging Face audio dataset and
pushes the result to the Hub as `burkimbia/wav2vec-mos`.

## Setup

```bash
uv sync
```

Set `HF_TOKEN` (for `push_to_hub`) and `WANDB_API_KEY` (for `report_to:
wandb`) as environment variables or in a `.env` file — both are loaded
automatically via `python-dotenv`.

## Training

Hyperparameters live in [`configs/train.yaml`](configs/train.yaml) (fields of
`Wav2VecConfig` in `src/wav2vec_mos/train.py`).

```bash
./scripts/train.sh
```

Override any field on the command line, or use another config:

```bash
./scripts/train.sh --num_train_epochs 10
CONFIG=configs/other.yaml ./scripts/train.sh
# without the script:
uv run wav2vec-mos train configs/train.yaml --num_train_epochs 10
```

The resolved config (YAML plus overrides) is saved as `train_config.json` in
the output directory and pushed to the Hub with the model.

## Inference

```bash
./scripts/infer.sh
# or a single local file:
./scripts/infer.sh --audio path/to/clip.wav
```

### ONNX

```bash
uv sync --extra onnx
uv run wav2vec-mos export-onnx --model_name_or_path burkimbia/wav2vec-mos --output_dir onnx
./scripts/infer.sh --model_name_or_path onnx --onnx
# another file in the same folder, e.g. the int8 export:
./scripts/infer.sh --model_name_or_path onnx --onnx --onnx_file model_int8.onnx
# straight from the Hub:
./scripts/infer.sh --onnx --onnx_file onnx/model_int8.onnx
```

Add `--quantize` to write int8 weights instead (dynamic quantization of the MatMuls: ~4× smaller
weights, usually faster on CPU; check WER against the fp32 export before relying on it).

Only the network is exported. Feature extraction and CTC decoding still run through the
`transformers` processor (NumPy only, no torch needed). For GPU inference, install
`onnxruntime-gpu` instead of `onnxruntime`.

## Docker

Build:

```bash
docker build -t wav2vec-mos:latest .
```

The image is based on `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel` and
reuses that base image's torch/CUDA install (`uv sync` skips torch,
torchvision, torchaudio, and the `nvidia-*` wheels) to keep the image small.

Run locally:

```bash
docker run --gpus all --rm \
    -e HF_TOKEN -e WANDB_API_KEY \
    wav2vec-mos:latest \
    scripts/train.sh
```

## Modal Training

`scripts/modal_train.py` runs `scripts/train.sh` (with `configs/train.yaml`, or `--config`) on a Modal GPU (default
A100-80GB), with outputs on the `wav2vec-mos-outputs` volume. It doesn't use
the Docker image.

Audio features are computed once on CPUs (`--prepare-features`) and saved to
the cache volume; the GPU run loads them.

```bash
uvx modal setup
export MODAL_PROFILE=burkimbia-project
uvx modal run scripts/modal_train.py --config configs/moore-speech-corpus.yaml --prepare-features
uvx modal run --detach scripts/modal_train.py --config configs/moore-speech-corpus.yaml --no-wait
uvx modal volume get wav2vec-mos-outputs wav2vec-mos-corpus ./outputs/
```

### Evaluation split

`burkimbia/moore-speech-corpus` has only a `train` split. `make-split` picks a
leak-free eval set: whole recordings, only `cleaned` non-duplicate clips whose
text appears nowhere else; duplicates stay in train. The result is committed in
`configs/splits/` and pinned to a dataset revision.

```bash
uv run wav2vec-mos make-split --dataset burkimbia/moore-speech-corpus \
    --revision <sha> --output configs/splits/moore-speech-corpus-eval.json
```

See the docstring of `scripts/modal_train.py` for the smoke test, overrides,
resuming and choosing the GPU.

## Vertex AI Training

See [VERTEX.md](docs/VERTEX.md) for mirroring the image to Artifact Registry
(manually or via the [`gcp-push.yml`](.github/workflows/gcp-push.yml) GitHub
Actions workflow), picking a region/accelerator, a `worker-pool-spec.yaml`
example, and a GPU smoke test.
