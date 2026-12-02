"""Score the tool-level checkpoint served by laya-serve (LAYA_URL, LAYA_MODEL=laya-tools). Stdlib only."""
import json
import os
import statistics
import sys
import time
import urllib.request

sys.dont_write_bytecode = True

import laya_ask
import laya_tool_test
import laya_tools

MODEL = os.environ.get("LAYA_MODEL", "laya-tools")


def ask(text):
    body = json.dumps({"model": MODEL, "state": text, "questions": laya_tools.questions()}).encode()
    request = urllib.request.Request(laya_ask.URL + "/v1/systemone", body, {"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as reply:
        answers = json.load(reply)["answers"]
    return answers, (time.perf_counter() - start) * 1000


def group_report(title, results):
    """results: (expected groups, opened groups)."""
    needed = sum(len(e) for e, _ in results)
    hit = sum(len(e & o) for e, o in results)
    extra = sum(len(o - e) for e, o in results)
    slots = len(results) * len(laya_tools.GROUPS) - needed
    exact = sum(e == o for e, o in results)
    print(f"{title}: group recall {hit}/{needed} ({hit / needed:.0%}), extra {extra}/{slots} "
          f"({extra / slots:.0%}), exact set {exact}/{len(results)} ({exact / len(results):.0%})")


def main():
    times = []
    top1 = []
    top3 = needed = 0
    groups = []
    print("== tool test")
    for text, tools in laya_tool_test.items():
        answers, ms = ask(text)
        times.append(ms)
        probs = answers["tool"]["probabilities"]
        ranked = sorted(probs, key=probs.get, reverse=True)
        wanted = tools or {"none"}
        top1.append((tools, ranked[0] in wanted))
        best = [t for t in ranked if t != "none"][:3]
        needed += len(tools)
        top3 += len(tools & set(best))
        opened = {g for g in laya_tools.GROUPS if answers[g]["noul"] >= 0.5}
        expected = {laya_tools.GROUP_OF[t] for t in tools}
        groups.append((expected, opened))
        if ranked[0] not in wanted or opened != expected:
            print(f"X expect={sorted(wanted)} top3={ranked[:3]} p={probs[ranked[0]]:.2f} groups={sorted(opened)} | {text}")
    n = len(top1)
    with_tool = [ok for tools, ok in top1 if tools]
    without = [ok for tools, ok in top1 if not tools]
    print(f"tool top-1: {sum(ok for _, ok in top1)}/{n} ({sum(ok for _, ok in top1) / n:.0%}); "
          f"needs a tool {sum(with_tool)}/{len(with_tool)}, needs none {sum(without)}/{len(without)}")
    print(f"tool recall in top-3 (none excluded): {top3}/{needed} ({top3 / needed:.0%})")
    group_report("groups on tool test", groups)

    print("\n== old 100 sentences (group labels)")
    old = []
    for text, expected in laya_ask.QUERIES + laya_ask.MORE + laya_ask.HARD:
        answers, ms = ask(text)
        times.append(ms)
        old.append((expected, {g for g in laya_tools.GROUPS if answers[g]["noul"] >= 0.5}))
    group_report("first 50", old[:50])
    group_report("last 50", old[50:])
    group_report("all 100", old)
    print(f"latency per request: mean {statistics.fmean(times):.0f} ms, median {statistics.median(times):.0f} ms")


if __name__ == "__main__":
    main()
