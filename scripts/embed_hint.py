"""How good is a tool hint: the tools (not `none`) whose probability reaches a threshold, at most 3.

Same features and heads as embed_ngram.py, with the L2 strength and n-gram weight its CV chose. The
out-of-fold row comes from 5-fold predictions on the training sentences; tests A and B are scored by tool,
the old 100 sentences by the group of the hinted tool.

    set -a; . ./.env; set +a
    <venv>/bin/python scripts/embed_hint.py
"""
import sys
import zlib

sys.dont_write_bytecode = True

import torch

import embed_linear as lin
import embed_ngram
import embed_router
import laya_ask
import laya_tool_data
import laya_tool_data_extra
import laya_tool_test
import laya_tool_test2
import laya_tools

DECAY, WEIGHT, MAX_HINTS = 3e-6, 0.3, 3
THRESHOLDS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7]


def hints(row, threshold):
    ranked = sorted((i for i, name in enumerate(lin.TOOLS) if name != "none"), key=row.__getitem__, reverse=True)
    return [lin.TOOLS[i] for i in ranked[:MAX_HINTS] if row[i] >= threshold]


def report(title, probs, wanted, group=lambda tool: tool):
    print(f"\n== {title}: {sum(bool(s) for s in wanted)} need a tool, {sum(not s for s in wanted)} need none")
    print("threshold | needed found | hinted right | no-tool hinted | tool msg: only wrong | hints/msg")
    for threshold in THRESHOLDS:
        found = need = right = said = noisy = quiet = wrong = with_tool = 0
        for row, expected in zip(probs, wanted):
            got = [group(t) for t in hints(row, threshold)]
            said += len(got)
            right += sum(g in expected for g in got)
            if expected:
                with_tool += 1
                need += len(expected)
                found += len(expected & set(got))
                wrong += bool(got) and not expected & set(got)
            else:
                quiet += 1
                noisy += bool(got)
        print(f"{threshold:9.2f} | {found / need:12.1%} | {right / max(said, 1):12.1%} | "
              f"{noisy / max(quiet, 1):14.1%} | {wrong / with_tool:20.1%} | {said / len(wanted):9.2f}")


def main():
    pairs = laya_tool_data_extra.rows()[0]
    texts = [t for t, _ in pairs]
    dense = torch.tensor(embed_router.embed(texts))
    y_tool, y_group = lin.targets(pairs)

    def train(keep):
        tfidf = embed_ngram.Tfidf([texts[i] for i in keep])
        x = torch.cat([dense[keep], WEIGHT * tfidf([texts[i] for i in keep])], 1)
        return tfidf, lin.train(x, y_tool[keep], y_group[keep], DECAY)

    def predict(model, x_dense, sentences):
        tfidf, heads = model
        with torch.no_grad():
            return heads[0](torch.cat([x_dense, WEIGHT * tfidf(sentences)], 1)).softmax(1).tolist()

    fold = [zlib.crc32(laya_tool_data.unaccented(t).lower().encode()) % lin.FOLDS for t in texts]
    out_of_fold = [None] * len(texts)
    for held in range(lin.FOLDS):
        out = [i for i, f in enumerate(fold) if f == held]
        model = train([i for i, f in enumerate(fold) if f != held])
        for i, row in zip(out, predict(model, dense[out], [texts[i] for i in out])):
            out_of_fold[i] = row
    labels = [{lin.TOOLS[j] for j in row.nonzero().flatten().tolist()} - {"none"} for row in y_tool]
    report("out-of-fold (training sentences)", out_of_fold, labels)

    model = train(list(range(len(texts))))
    for title, items, by_group in (
        ("test A", list(laya_tool_test.items()), False),
        ("test B", [(t, s) for t, s, _ in laya_tool_test2.items()], False),
        ("old 100, by group", laya_ask.QUERIES + laya_ask.MORE + laya_ask.HARD, True),
    ):
        sentences = [t for t, _ in items]
        probs = predict(model, torch.tensor(embed_router.embed(sentences)), sentences)
        group = (lambda tool: laya_tools.GROUP_OF[tool]) if by_group else (lambda tool: tool)
        report(title, probs, [set(s) for _, s in items], group)


if __name__ == "__main__":
    main()
