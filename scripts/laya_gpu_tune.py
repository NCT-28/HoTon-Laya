"""Free the GPU, fine-tune Laya on it, load the gateway's model again (also when training fails).

Chat is down while this runs. Needs GATEWAY_API_KEY and a python with CUDA torch and laya (LAYA_PYTHON).

    set -a; . ./.env; set +a
    LAYA_PYTHON=/path/to/venv/bin/python python3 scripts/laya_gpu_tune.py
"""
import json
import os
import pathlib
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
URL = "http://" + os.environ.get("GATEWAY_BIND", "127.0.0.1:5408")


def call(path, body=None, timeout=30):
    headers = {"Authorization": "Bearer " + os.environ["GATEWAY_API_KEY"], "Content-Type": "application/json"}
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(URL + path, data, headers, method="GET" if body is None else "POST")
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.load(reply)


def main():
    train_python = os.environ["LAYA_PYTHON"]
    before = call("/api/inference/status")
    print("before:", json.dumps(before), flush=True)
    if not before["loaded"]:
        sys.exit("no model is loaded; not touching the gateway")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("terminated"))

    started = time.time()
    try:
        print("unload:", call("/api/models/unload", {}, timeout=120), flush=True)
        env = {k: v for k, v in os.environ.items() if k != "GATEWAY_API_KEY"}
        env["HF_HUB_OFFLINE"] = "1"
        code = subprocess.run([train_python, "-u", str(ROOT / "laya_tool_finetune.py")], env=env, check=False).returncode
        print("train exit code:", code, flush=True)
    finally:
        # The same body as the startup autoload: only the model name, so the gateway picks the same settings.
        print("load:", call("/api/models/load", {"model": before["model"]}, timeout=900), flush=True)
        after = call("/api/inference/status")
        print("after:", json.dumps(after), flush=True)
        print("settings differ:", {k: (before[k], after.get(k)) for k in before if before[k] != after.get(k)} or "none")
        reply = call("/v1/chat/completions",
                     {"messages": [{"role": "user", "content": "Reply with: ok"}], "max_tokens": 16}, timeout=300)
        print("chat check: finish_reason =", reply["choices"][0].get("finish_reason"))
        print(f"chat was down about {(time.time() - started) / 60:.1f} min", flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()
