"""Linear heads on e5 + character n-gram TF-IDF (the idea of semantic-router's hybrid router).

Features: the e5 vector, followed by WEIGHT * an L2-normalised TF-IDF vector of the 3-5 character grams of
the unaccented, lower-cased text. L2 strength and WEIGHT are chosen by 5-fold CV tool top-1 on the training
sentences; each group threshold is the highest one (at most 0.5) with 90% out-of-fold recall. Vocabulary and
idf come from the training rows of the fold. Same tests as embed_compare.py.

    set -a; . ./.env; set +a
    <venv>/bin/python scripts/embed_ngram.py
"""
import math
import statistics
import sys
import time
import zlib
from collections import Counter

sys.dont_write_bytecode = True

import torch

import embed_compare
import embed_linear as lin
import embed_router
import laya_ask
import laya_tool_data
import laya_tool_data_extra
import laya_tool_eval
import laya_tool_test
import laya_tool_test2
import laya_tools

DECAYS = [3e-6, 1e-5, 3e-5, 1e-4]
WEIGHTS = [0.3, 1.0, 2.0]
SIZES = (3, 4, 5)
MIN_DF = 2


def grams(text):
    padded = f" {laya_tool_data.unaccented(text.lower())} "
    return Counter(padded[i:i + n] for n in SIZES for i in range(len(padded) - n + 1))


class Tfidf:
    def __init__(self, texts):
        df = Counter(g for t in texts for g in grams(t))
        kept = [g for g, count in df.items() if count >= MIN_DF]
        self.vocab = {g: i for i, g in enumerate(kept)}
        self.idf = [math.log(len(texts) / df[g]) for g in kept]

    def __call__(self, texts):
        matrix = torch.zeros(len(texts), len(self.vocab))
        for row, text in enumerate(texts):
            for g, count in grams(text).items():
                column = self.vocab.get(g)
                if column is not None:
                    matrix[row, column] = (1 + math.log(count)) * self.idf[column]
        return torch.nn.functional.normalize(matrix, dim=1)


def fit(pairs, dense):
    texts = [t for t, _ in pairs]
    y_tool, y_group = lin.targets(pairs)
    fold = torch.tensor([zlib.crc32(laya_tool_data.unaccented(t).lower().encode()) % lin.FOLDS for t in texts])
    parts = []
    for held in range(lin.FOLDS):
        keep, out = (fold != held).nonzero().flatten().tolist(), (fold == held).nonzero().flatten().tolist()
        tfidf = Tfidf([texts[i] for i in keep])
        parts.append((keep, out, tfidf([texts[i] for i in keep]), tfidf([texts[i] for i in out])))
    best = None
    for weight in WEIGHTS:
        for decay in DECAYS:
            right, probs = 0, torch.zeros_like(y_group)
            for keep, out, sparse_keep, sparse_out in parts:
                heads = lin.train(torch.cat([dense[keep], weight * sparse_keep], 1), y_tool[keep], y_group[keep], decay)
                x = torch.cat([dense[out], weight * sparse_out], 1)
                with torch.no_grad():
                    pick = heads[0](x).argmax(1)
                    probs[out] = heads[1](x).sigmoid()
                right += int((y_tool[out][torch.arange(len(pick)), pick] > 0).sum())
            print(f"  cv weight={weight:g} decay={decay:g}: tool top-1 {right / len(pairs):.1%}", flush=True)
            if best is None or right > best[0]:
                best = (right, weight, decay, probs)
    right, weight, decay, probs = best
    thresholds = []
    for g in range(len(lin.GROUPS)):
        positive = probs[y_group[:, g] == 1, g].sort(descending=True).values
        thresholds.append(min(0.5, float(positive[int(embed_compare.TARGET_RECALL * len(positive) + 0.999) - 1])))
    predicted = probs >= torch.tensor(thresholds)
    hit, extra = int((predicted & (y_group == 1)).sum()), int((predicted & (y_group == 0)).sum())
    print(f"chosen: weight={weight:g} decay={decay:g}; cv tool top-1 {right / len(pairs):.1%}")
    print("thresholds: " + " ".join(f"{g}={t:.2f}" for g, t in zip(lin.GROUPS, thresholds)))
    print(f"cv groups at those thresholds: recall {hit / int(y_group.sum()):.1%}, "
          f"extra {extra / int((y_group == 0).sum()):.1%}")
    tfidf = Tfidf(texts)
    heads = lin.train(torch.cat([dense, weight * tfidf(texts)], 1), y_tool, y_group, decay)
    return heads, thresholds, tfidf, weight


def main():
    pairs = laya_tool_data_extra.rows()[0]
    start = time.time()
    dense = torch.tensor(embed_router.embed([t for t, _ in pairs]))
    heads, thresholds, tfidf, weight = fit(pairs, dense)
    numbers = sum(p.numel() for p in heads.parameters())
    print(f"sentences {len(pairs)}, grams {len(tfidf.vocab)}, weights {numbers} "
          f"({numbers * 4 / 1e6:.1f} MB as f32), embed + cv + train {time.time() - start:.0f} s")

    times = []

    def predict(text):
        started = time.perf_counter()
        x = torch.cat([torch.tensor(embed_router.embed([text])), weight * tfidf([text])], 1)
        with torch.no_grad():
            tool, group = heads[0](x)[0].softmax(0), heads[1](x)[0].sigmoid()
        times.append((time.perf_counter() - started) * 1000)
        return tool.tolist(), group.tolist()

    test_a = list(laya_tool_test.items())
    test_b = [(t, s) for t, s, _ in laya_tool_test2.items()]
    old = laya_ask.QUERIES + laya_ask.MORE + laya_ask.HARD
    for title, items, by_tool in (("test A", test_a, True), ("test B", test_b, True), ("old 100", old, False)):
        results = [predict(t) for t, _ in items]
        print(f"\n== {title}")
        if by_tool:
            ranked = [[lin.TOOLS[i] for i in sorted(range(len(p)), key=p.__getitem__, reverse=True)]
                      for p, _ in results]
            ok = [r[0] in (s or {"none"}) for r, (_, s) in zip(ranked, items)]
            needed = sum(len(s) for _, s in items)
            top3 = sum(len(s & set([t for t in r if t != "none"][:3])) for r, (_, s) in zip(ranked, items))
            print(f"tool top-1: {sum(ok)}/{len(ok)} ({sum(ok) / len(ok):.1%}); top-3: {top3}/{needed} "
                  f"({top3 / needed:.1%})")
            if title == "test B":
                for i, style in enumerate(laya_tool_test2.STYLES):
                    part = [o for o, (_, _, st) in zip(ok, laya_tool_test2.items()) if st == style]
                    print(f"  {style}: {sum(part)}/{len(part)} ({sum(part) / len(part):.1%})")
        for label, cut in (("0.5", [0.5] * len(lin.GROUPS)), ("cv", thresholds)):
            opened = [({laya_tools.GROUP_OF[t] for t in s} if by_tool else s,
                       {g for g, p, c in zip(lin.GROUPS, group, cut) if p >= c})
                      for (_, group), (_, s) in zip(results, items)]
            laya_tool_eval.group_report(f"[threshold {label}]", opened)
    print(f"\nlatency per request: mean {statistics.fmean(times):.1f} ms, median {statistics.median(times):.1f} ms")


if __name__ == "__main__":
    main()
