"""Fine-tune laya-multilingual on tool-level labels (laya_tool_data.py). Writes scripts/laya_out/ckpt-tools.

    python scripts/laya_tool_finetune.py        # LAYA_TRAIN_DEVICE=cpu to force CPU
"""
import json
import os
import pathlib
import sys
import time
from collections import Counter

sys.dont_write_bytecode = True

from laya.train import TrainConfig, finetune, resolve_checkpoint_dir

import laya_tool_data
import laya_tools

BASE = "convaiinnovations/laya-multilingual"
OUT = pathlib.Path(__file__).resolve().parent / "laya_out"


def to_row(text, tools):
    groups = {laya_tools.GROUP_OF[t] for t in tools}
    gold = {g: {"probabilities": {"true": float(g in groups), "false": float(g not in groups)}}
            for g in laya_tools.GROUPS}
    wanted = tools or {"none"}
    gold["tool"] = {"probabilities": {t: 1 / len(wanted) for t in wanted}}
    return {"state": text, "questions": laya_tools.questions(), "gold": gold}


def main():
    kept, dropped = laya_tool_data.rows()
    print(f"training sentences: {len(kept)}, dropped as close to a test sentence: {len(dropped)}")
    counts = Counter(t for _, tools in kept for t in (tools or {"none"}))
    print(" ".join(f"{t}={n}" for t, n in counts.most_common()))

    OUT.mkdir(exist_ok=True)
    data = OUT / "train-tools.jsonl"
    data.write_text("".join(json.dumps(to_row(*p), ensure_ascii=False) + "\n" for p in kept), encoding="utf-8")

    # 29 options need a longer question head than the checkpoint's 256 tokens.
    config = TrainConfig(epochs=4, micro_batch=8, grad_accum=2, shuffle_options=("choice",),
                         head_max_len=768, max_len=1024, log_every=100)
    start = time.time()
    summary = finetune(str(data), resolve_checkpoint_dir(BASE), str(OUT / "ckpt-tools"), config,
                       device=os.environ.get("LAYA_TRAIN_DEVICE", "cuda"))
    print(f"done in {(time.time() - start) / 60:.1f} min: {summary['output_dir']}")


if __name__ == "__main__":
    main()
