import argparse
import dataclasses
from pathlib import Path

from dotenv import load_dotenv
from transformers import HfArgumentParser


def _config_args(path: str, config_cls) -> list[str]:
    """A YAML config as command-line options, so options given after it win."""
    import yaml

    values = yaml.safe_load(Path(path).read_text()) or {}
    fields = {f.name for f in dataclasses.fields(config_cls)}
    unknown = sorted(set(values) - fields)
    if unknown:
        raise SystemExit(f"{path}: unknown option(s) {', '.join(unknown)}")
    args = []
    for key, value in values.items():
        if value is None:
            continue
        if isinstance(value, bool):
            value = "true" if value else "false"
        args += [f"--{key}", str(value)]
    return args


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(prog="wav2vec-mos", add_help=False)
    parser.add_argument("command", choices=["train", "infer", "export-onnx", "make-split"])
    args, remaining = parser.parse_known_args()

    if args.command == "train":
        from wav2vec_mos.train import Wav2VecConfig, train

        # `train [config.yaml] [--option value ...]`
        if remaining and remaining[0].endswith((".yaml", ".yml")):
            remaining = _config_args(remaining[0], Wav2VecConfig) + remaining[1:]
        (cfg,) = HfArgumentParser(Wav2VecConfig).parse_args_into_dataclasses(remaining)
        train(cfg)
    elif args.command == "make-split":
        from wav2vec_mos.split import SplitConfig, make_split

        (cfg,) = HfArgumentParser(SplitConfig).parse_args_into_dataclasses(remaining)
        make_split(cfg)
    elif args.command == "export-onnx":
        from wav2vec_mos.export_onnx import Wav2VecExportConfig, export_onnx

        (cfg,) = HfArgumentParser(Wav2VecExportConfig).parse_args_into_dataclasses(remaining)
        export_onnx(cfg)
    else:
        from wav2vec_mos.infer import Wav2VecInferConfig, infer

        (cfg,) = HfArgumentParser(Wav2VecInferConfig).parse_args_into_dataclasses(remaining)
        infer(cfg)
