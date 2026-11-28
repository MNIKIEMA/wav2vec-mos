"""Choose a leak-free evaluation set for a dataset with one `train` split.

Rows of one recording stay together, and eval only gets recordings whose clips
are all `subset == cleaned`, not `duplicate`, and whose texts appear nowhere else
(no duplicate row and no other recording reads the same text). The train split
keeps every other row, duplicates included. Clips are drawn per `source` in
proportion to its share of the dataset.

Only metadata columns are read (no audio download). The output lists the eval
`id`s and the dataset revision they belong to; pass it to training with
`--eval_ids_file`.
"""

import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SplitConfig:
    dataset: str
    output: str
    revision: str = ""
    eval_size: int = 2000
    seed: int = 42
    text_column: str = "text"


def _normalize(text: str) -> str:
    from wav2vec_mos.train import _clean_text

    return " ".join(_clean_text({"t": text}, "t")["t"].split())


def _read_metadata(dataset: str, revision: str):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    revision = revision or HfApi().dataset_info(dataset).sha
    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{dataset}@{revision}/data/train-*.parquet"))
    if not files:
        raise SystemExit(f"No data/train-*.parquet files in {dataset}@{revision}")
    columns = ["id", "recording_id", "text", "source", "subset", "duplicate"]
    table = pa.concat_tables([pq.read_table(f, columns=columns, filesystem=fs) for f in files])
    return table.to_pandas(), revision


def make_split(cfg: SplitConfig) -> None:
    df, revision = _read_metadata(cfg.dataset, cfg.revision)
    df["norm"] = df[cfg.text_column].map(_normalize)

    duplicate = df["duplicate"].fillna(False).astype(bool)
    duplicate_texts = set(df.loc[duplicate, "norm"])
    recordings_per_text = df.groupby("norm")["recording_id"].nunique()
    shared_texts = set(recordings_per_text[recordings_per_text > 1].index)
    df["eligible"] = (
        (df["subset"] == "cleaned")
        & ~duplicate
        & ~df["norm"].isin(duplicate_texts | shared_texts)
        & (df["norm"] != "")
    )

    recordings = df.groupby("recording_id").agg(
        eligible=("eligible", "all"), clips=("id", "size"), source=("source", "first")
    )
    candidates = recordings[recordings["eligible"]]

    rng = random.Random(cfg.seed)
    share = df["source"].value_counts(normalize=True)
    chosen: list[str] = []
    for source in sorted(share.index):
        target = round(cfg.eval_size * share[source])
        pool = sorted(candidates.index[candidates["source"] == source])
        rng.shuffle(pool)
        count = 0
        for recording_id in pool:
            clips = int(candidates.at[recording_id, "clips"])
            if count + clips <= target:
                chosen.append(recording_id)
                count += clips
            if count >= target:
                break

    eval_rows = df[df["recording_id"].isin(set(chosen))]
    eval_texts = set(eval_rows["norm"])
    train_rows = df[~df.index.isin(eval_rows.index)]
    leaked = int(train_rows["norm"].isin(eval_texts).sum())
    if leaked:
        raise SystemExit(f"{leaked} train rows share a text with eval; refusing to write the split")

    summary = {
        "eval_clips": len(eval_rows),
        "train_clips": len(train_rows),
        "eval_by_source": eval_rows["source"].value_counts().sort_index().to_dict(),
    }
    out = {
        "dataset": cfg.dataset,
        "revision": revision,
        "seed": cfg.seed,
        "rule": "whole recordings; all clips cleaned, not duplicate, text unique to the recording",
        **summary,
        "eval_ids": sorted(eval_rows["id"]),
    }
    Path(cfg.output).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg.output).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"output": cfg.output, "revision": revision, **summary}, indent=2))
