"""Semantic router over the gateway's /v1/embeddings (multilingual-e5-small), scored like laya_ask.py.

A group's score for a request is the mean cosine to its TOP_K nearest example sentences; the group opens
when the score reaches that group's threshold. Thresholds are fitted leave-one-out on the training
sentences (laya_train_data.py) only; the 50 sentences of laya_ask.py are the holdout. Stdlib only.

    set -a; . ./.env; set +a          # GATEWAY_API_KEY
    python3 scripts/embed_router.py   # GATEWAY_URL overrides http://127.0.0.1:5408
"""
import json
import os
import statistics
import sys
import time
import urllib.request

sys.dont_write_bytecode = True

import laya_ask
import laya_train_data

URL = os.environ.get("GATEWAY_URL", "http://127.0.0.1:5408")
TOP_K = 5  # chosen before the first run; do not tune it on the holdout
BATCH = 64  # the gateway's limit
GROUPS = list(laya_ask.GROUPS)


def embed(texts):
    key = os.environ.get("GATEWAY_API_KEY")
    if not key:
        sys.exit("GATEWAY_API_KEY is not set")
    vectors = []
    for start in range(0, len(texts), BATCH):
        body = json.dumps({"input": [f"query: {t}" for t in texts[start:start + BATCH]]}).encode()
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
        request = urllib.request.Request(URL + "/v1/embeddings", body, headers)
        with urllib.request.urlopen(request, timeout=120) as reply:
            data = json.load(reply)["data"]
        vectors += [item["embedding"] for item in sorted(data, key=lambda item: item["index"])]
    return vectors


def scores(vector, examples, skip=None):
    """Per group: mean of the TOP_K highest cosines (the gateway returns unit vectors)."""
    near = {g: [] for g in GROUPS}
    for index, (other, groups) in enumerate(examples):
        if index != skip and groups:
            cosine = sum(a * b for a, b in zip(vector, other))
            for g in groups:
                near[g].append(cosine)
    return {g: statistics.fmean(sorted(near[g], reverse=True)[:TOP_K]) for g in GROUPS}


def fit(examples):
    """Per group, the threshold with the best F2 (a missed group costs more than an extra one)."""
    held_out = [(scores(v, examples, skip=i), groups) for i, (v, groups) in enumerate(examples)]
    thresholds = {}
    for g in GROUPS:
        def f2(threshold):
            hit = sum(s[g] >= threshold and g in groups for s, groups in held_out)
            extra = sum(s[g] >= threshold and g not in groups for s, groups in held_out)
            missed = sum(s[g] < threshold and g in groups for s, groups in held_out)
            return 5 * hit / (5 * hit + 4 * missed + extra) if hit else 0.0

        thresholds[g] = max(sorted(s[g] for s, _ in held_out), key=f2)
    return thresholds


def report(title, results):
    names = [*GROUPS, "none"]
    need = {g: 0 for g in names}
    opened_hit = {g: 0 for g in names}
    top_hit = {g: 0 for g in names}
    extra = exact = top_ok = 0
    for expected, opened, top in results:
        wanted = expected or {"none"}
        for g in wanted:
            need[g] += 1
            opened_hit[g] += g in opened or (g == "none" and not opened)
            top_hit[g] += g == top
        extra += len(opened - expected)
        exact += opened == expected
        top_ok += top in wanted
    n = len(results)
    needed = sum(need[g] for g in GROUPS)
    hit = sum(opened_hit[g] for g in GROUPS)
    print(f"\n== {title} ({n} queries)")
    print(f"opened: recall {hit}/{needed} groups, {extra}/{n * len(GROUPS) - needed} extra opens, "
          f"exact set {exact}/{n}")
    print(f"top-1 (compare with laya `choice`): {top_ok}/{n}")
    for g in names:
        print(f"  {g:5} top-1 {top_hit[g]}/{need[g]}  opened {opened_hit[g]}/{need[g]}")


def main():
    train, dropped = laya_train_data.rows()
    holdout = laya_ask.QUERIES + laya_ask.MORE
    print(f"examples: {len(train)} (dropped as close to holdout: {len(dropped)}), top_k={TOP_K}")
    examples = list(zip(embed([text for text, _ in train]), (groups for _, groups in train)))
    thresholds = fit(examples)
    print("thresholds: " + " ".join(f"{g}={t:.3f}" for g, t in thresholds.items()))

    results, times = [], []
    for number, (text, expected) in enumerate(holdout, 1):
        start = time.perf_counter()
        score = scores(embed([text])[0], examples)
        times.append((time.perf_counter() - start) * 1000)
        opened = {g for g in GROUPS if score[g] >= thresholds[g]}
        top = max(opened, key=lambda g: score[g] - thresholds[g]) if opened else "none"
        results.append((expected, opened, top))
        print(f"{number:2}. {'OK' if opened == expected else 'X '} expect={sorted(expected)} "
              f"opened={sorted(opened)} | " + " ".join(f"{g}={score[g]:.3f}" for g in GROUPS) + f" | {text}")

    first = len(laya_ask.QUERIES)
    report("first 20", results[:first])
    report("new 30", results[first:])
    report("all", results)
    print(f"latency per request (embed + score): mean {statistics.fmean(times):.0f} ms, "
          f"median {statistics.median(times):.0f} ms")


if __name__ == "__main__":
    main()
