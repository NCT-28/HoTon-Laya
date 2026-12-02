"""Fine-tune laya-multilingual to pick tool groups, on CPU. Needs the venv that has `laya` installed.

    python scripts/laya_finetune.py                 # writes scripts/laya_out/ckpt
    LAYA_EXTRA_MODELS='{"laya-ft":"<abs path>/scripts/laya_out/ckpt"}' LAYA_MODELS=laya-ft ... laya-serve
    LAYA_MODEL=laya-ft python3 scripts/laya_ask.py  # score on the 50 holdout sentences

Everything produced lands in scripts/laya_out/ (gitignored).
"""
import json
import pathlib
import sys
import time

sys.dont_write_bytecode = True

import torch
from laya.train import TrainConfig, finetune, resolve_checkpoint_dir

import laya_ask
import laya_train_data

BASE = "convaiinnovations/laya-multilingual"
OUT = pathlib.Path(__file__).resolve().parent / "laya_out"


def to_row(text, groups):
    """One state, labelled for the same questions laya_ask.py sends."""
    questions = {g: {"type": "noul", "instructions": q} for g, q in laya_ask.GROUPS.items()}
    questions["pick"] = laya_ask.CHOICE
    gold = {g: {"probabilities": {"true": float(g in groups), "false": float(g not in groups)}}
            for g in laya_ask.GROUPS}
    wanted = groups or {"none"}
    gold["pick"] = {"probabilities": {g: 1 / len(wanted) for g in wanted}}
    return {"state": text, "questions": questions, "gold": gold}


def main():
    kept, dropped = laya_train_data.rows()
    print(f"training sentences: {len(kept)}, dropped as close to holdout: {len(dropped)}")
    for text in dropped:
        print("  dropped:", text)
    for g in [*laya_ask.GROUPS, "none"]:
        print(f"  {g}: {sum(g in (groups or {'none'}) for _, groups in kept)}")

    OUT.mkdir(exist_ok=True)
    data = OUT / "train.jsonl"
    data.write_text("".join(json.dumps(to_row(*p), ensure_ascii=False) + "\n" for p in kept), encoding="utf-8")

    torch.set_num_threads(6)  # physical cores
    config = TrainConfig(epochs=4, micro_batch=8, grad_accum=2, shuffle_options=("choice",), log_every=20)
    start = time.time()
    summary = finetune(str(data), resolve_checkpoint_dir(BASE), str(OUT / "ckpt"), config, device="cpu")
    print(f"done in {(time.time() - start) / 60:.1f} min: {summary['output_dir']}")


if __name__ == "__main__":
    main()
