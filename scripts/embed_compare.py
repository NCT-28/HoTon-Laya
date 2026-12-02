"""e5 + linear heads: old vs enlarged training set, fixed vs cross-validated group thresholds.

The per-group threshold is the highest one that still reaches TARGET_RECALL on out-of-fold predictions of
the training sentences. No test sentence is used to choose anything.

    set -a; . ./.env; set +a
    <venv>/bin/python scripts/embed_compare.py
"""
import difflib
import sys
import zlib

sys.dont_write_bytecode = True

import torch

import embed_linear as lin
import embed_router
import laya_ask
import laya_tool_data
import laya_tool_data_extra
import laya_tool_eval
import laya_tool_test
import laya_tool_test2
import laya_tools

TARGET_RECALL = 0.90  # fixed before the first run


def without_test2(pairs):
    held = [laya_tool_data.unaccented(t.lower()) for t, _, _ in laya_tool_test2.items()]
    return [p for p in pairs
            if not any(difflib.SequenceMatcher(None, laya_tool_data.unaccented(p[0].lower()), h).ratio() > 0.8
                       for h in held)]


def fit(pairs, x):
    """Heads trained on all of `pairs`, plus per-group thresholds from out-of-fold predictions."""
    y_tool, y_group = lin.targets(pairs)
    fold = torch.tensor([zlib.crc32(laya_tool_data.unaccented(t).lower().encode()) % lin.FOLDS for t, _ in pairs])
    best = None
    for decay in lin.DECAYS[:5]:
        tool_right, group_probs = 0, torch.zeros_like(y_group)
        for held in range(lin.FOLDS):
            keep, out = fold != held, fold == held
            heads = lin.train(x[keep], y_tool[keep], y_group[keep], decay)
            with torch.no_grad():
                pick = heads[0](x[out]).argmax(1)
                group_probs[out] = heads[1](x[out]).sigmoid()
            tool_right += int((y_tool[out][torch.arange(len(pick)), pick] > 0).sum())
        if best is None or tool_right > best[0]:
            best = (tool_right, decay, group_probs)
    right, decay, probs = best
    thresholds = []
    for g in range(len(lin.GROUPS)):
        positive = probs[y_group[:, g] == 1, g].sort(descending=True).values
        thresholds.append(min(0.5, float(positive[int(TARGET_RECALL * len(positive) + 0.999) - 1])))
    predicted = probs >= torch.tensor(thresholds)
    hit = int((predicted & (y_group == 1)).sum())
    extra = int((predicted & (y_group == 0)).sum())
    print(f"  cv: tool top-1 {right / len(pairs):.1%}, decay={decay:g}")
    print("  thresholds: " + " ".join(f"{g}={t:.2f}" for g, t in zip(lin.GROUPS, thresholds)))
    print(f"  cv groups at those thresholds: recall {hit / int(y_group.sum()):.1%}, "
          f"extra {extra / int((y_group == 0).sum()):.1%}")
    return lin.train(x, y_tool, y_group, decay), thresholds


def main():
    sets = {"old": without_test2(laya_tool_data.rows()[0]), "new": laya_tool_data_extra.rows()[0]}
    tests = [("test A (138)", [(t, s) for t, s in laya_tool_test.items()]),
             ("test B (105, written before the new data)", [(t, s) for t, s, _ in laya_tool_test2.items()])]
    old100 = laya_ask.QUERIES + laya_ask.MORE + laya_ask.HARD
    texts = sorted({t for pairs in sets.values() for t, _ in pairs}
                   | {t for _, pairs in tests for t, _ in pairs} | {t for t, _ in old100})
    vector = dict(zip(texts, embed_router.embed(texts)))

    def matrix(names):
        return torch.tensor([vector[t] for t in names])

    for name, pairs in sets.items():
        print(f"\n######## {name} training set: {len(pairs)} sentences")
        heads, thresholds = fit(pairs, matrix([t for t, _ in pairs]))

        def predict(items):
            with torch.no_grad():
                x = matrix([t for t, _ in items])
                return heads[0](x).softmax(1), heads[1](x).sigmoid()

        for title, items in tests:
            tool, _ = predict(items)
            order = tool.argsort(1, descending=True)
            ranked = [[lin.TOOLS[i] for i in row] for row in order.tolist()]
            ok = [r[0] in (s or {"none"}) for r, (_, s) in zip(ranked, items)]
            needed = sum(len(s) for _, s in items)
            top3 = sum(len(s & set([t for t in r if t != "none"][:3])) for r, (_, s) in zip(ranked, items))
            print(f"\n== {title}\ntool top-1: {sum(ok)}/{len(ok)} ({sum(ok) / len(ok):.1%}); "
                  f"top-3: {top3}/{needed} ({top3 / needed:.1%})")
            if title.startswith("test B"):
                for i, style in enumerate(laya_tool_test2.STYLES):
                    part = [o for o, (_, _, st) in zip(ok, laya_tool_test2.items()) if st == style]
                    print(f"  {style}: {sum(part)}/{len(part)} ({sum(part) / len(part):.1%})")
        for title, items in [*tests, ("old 100", old100)]:
            _, group = predict(items)
            for label, cut in (("0.5", [0.5] * len(lin.GROUPS)), ("cv", thresholds)):
                results = []
                for row, (_, s) in zip(group.tolist(), items):
                    expected = {laya_tools.GROUP_OF[t] for t in s} if title != "old 100" else s
                    results.append((expected, {g for g, p, c in zip(lin.GROUPS, row, cut) if p >= c}))
                laya_tool_eval.group_report(f"{title} [threshold {label}]", results)


if __name__ == "__main__":
    main()
