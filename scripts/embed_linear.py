"""Linear classifier on the gateway's multilingual-e5-small embeddings, scored like laya_tool_eval.py.

Two linear heads on the same vector: softmax over the 28 tools and `none` (laya's `choice`), and one
sigmoid per group (laya's `noul`, threshold 0.5). Trained on laya_tool_data.py; the L2 strength is chosen
by 5-fold cross-validation on those sentences only. Needs torch (the laya venv has it) and the gateway.

    set -a; . ./.env; set +a                    # GATEWAY_API_KEY
    <venv>/bin/python scripts/embed_linear.py
"""
import statistics
import sys
import time
import zlib

sys.dont_write_bytecode = True

import torch

import embed_router
import laya_ask
import laya_tool_data
import laya_tool_eval
import laya_tool_test
import laya_tools

TOOLS = list(laya_tools.CHOICE["criteria"])  # 28 tools and "none"
GROUPS = list(laya_tools.GROUPS)
DECAYS = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]
FOLDS = 5


def targets(pairs):
    tool = torch.zeros(len(pairs), len(TOOLS))
    group = torch.zeros(len(pairs), len(GROUPS))
    for row, (_, tools) in enumerate(pairs):
        wanted = tools or {"none"}
        for name in wanted:
            tool[row, TOOLS.index(name)] = 1 / len(wanted)
        for name in tools:
            group[row, GROUPS.index(laya_tools.GROUP_OF[name])] = 1.0
    return tool, group


def train(x, y_tool, y_group, decay):
    torch.manual_seed(0)
    heads = torch.nn.ModuleList([torch.nn.Linear(x.shape[1], y_tool.shape[1]),
                                 torch.nn.Linear(x.shape[1], y_group.shape[1])])
    optimizer = torch.optim.LBFGS(heads.parameters(), max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(heads[0](x), y_tool)
        loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(heads[1](x), y_group)
        loss = loss + decay * sum((head.weight ** 2).sum() for head in heads)
        loss.backward()
        return loss

    optimizer.step(closure)
    return heads


def cross_validate(pairs, x, y_tool, y_group):
    # A sentence and its unaccented copy share a fold.
    fold = torch.tensor([zlib.crc32(laya_tool_data.unaccented(t).lower().encode()) % FOLDS for t, _ in pairs])
    results = {}
    for decay in DECAYS:
        right = 0
        for held in range(FOLDS):
            keep, out = fold != held, fold == held
            heads = train(x[keep], y_tool[keep], y_group[keep], decay)
            with torch.no_grad():
                best = heads[0](x[out]).argmax(1)
            right += int((y_tool[out][torch.arange(len(best)), best] > 0).sum())
        results[decay] = right / len(pairs)
        print(f"  cv decay={decay:g}: tool top-1 {results[decay]:.3f}", flush=True)
    return max(results, key=results.get)


def main():
    pairs, dropped = laya_tool_data.rows()
    print(f"training sentences: {len(pairs)}, dropped as close to a test sentence: {len(dropped)}")
    start = time.time()
    x = torch.tensor(embed_router.embed([t for t, _ in pairs]))
    embed_seconds = time.time() - start
    y_tool, y_group = targets(pairs)
    start = time.time()
    decay = cross_validate(pairs, x, y_tool, y_group)
    heads = train(x, y_tool, y_group, decay)
    print(f"embed {embed_seconds:.0f} s, cv + train {time.time() - start:.0f} s, decay={decay:g}")

    times = []

    def predict(text):
        started = time.perf_counter()
        vector = torch.tensor(embed_router.embed([text]))
        with torch.no_grad():
            tool = heads[0](vector)[0].softmax(0)
            group = heads[1](vector)[0].sigmoid()
        times.append((time.perf_counter() - started) * 1000)
        return dict(zip(TOOLS, tool.tolist())), {g for g, p in zip(GROUPS, group.tolist()) if p >= 0.5}

    print("\n== tool test")
    top1, groups, styles = [], [], {}
    top3 = needed = 0
    for text, tools in laya_tool_test.items():
        probs, opened = predict(text)
        ranked = sorted(probs, key=probs.get, reverse=True)
        wanted = tools or {"none"}
        ok = ranked[0] in wanted
        top1.append((tools, ok))
        needed += len(tools)
        top3 += len(tools & set([t for t in ranked if t != "none"][:3]))
        expected = {laya_tools.GROUP_OF[t] for t in tools}
        groups.append((expected, opened))
        styles[text] = ok
        if not ok or opened != expected:
            print(f"X expect={sorted(wanted)} top3={ranked[:3]} p={probs[ranked[0]]:.2f} "
                  f"groups={sorted(opened)} | {text}")
    n = len(top1)
    right = sum(ok for _, ok in top1)
    with_tool = [ok for tools, ok in top1 if tools]
    without = [ok for tools, ok in top1 if not tools]
    print(f"tool top-1: {right}/{n} ({right / n:.0%}); needs a tool {sum(with_tool)}/{len(with_tool)}, "
          f"needs none {sum(without)}/{len(without)}")
    print(f"tool recall in top-3 (none excluded): {top3}/{needed} ({top3 / needed:.0%})")
    laya_tool_eval.group_report("groups on tool test", groups)

    print("\n== old 100 sentences (group labels)")
    old = [(expected, predict(text)[1]) for text, expected in laya_ask.QUERIES + laya_ask.MORE + laya_ask.HARD]
    laya_tool_eval.group_report("first 50", old[:50])
    laya_tool_eval.group_report("last 50", old[50:])
    laya_tool_eval.group_report("all 100", old)
    print(f"latency per request (embed + classify): mean {statistics.fmean(times):.0f} ms, "
          f"median {statistics.median(times):.0f} ms")


if __name__ == "__main__":
    main()
