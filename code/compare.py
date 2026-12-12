import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from run import ROOT, OUT, STRATEGIES


def main():
    p = argparse.ArgumentParser(description="Compare both GGUF models and generate predictions using the validation winner.")
    p.add_argument("--server", required=True)
    p.add_argument("--gemma", required=True)
    p.add_argument("--mamay", required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--port", type=int, default=8134)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    def evaluate(model, jobs):
        cmd = [args.server, "-m", getattr(args, model), "--alias", model, "--port", str(args.port),
               "-ngl", "99", "-np", str(args.workers), "-c", str(1536*args.workers)]
        if args.device:
            cmd += ["--device", args.device]
        with (OUT / (model+"-server.log")).open("a", encoding="utf-8") as log:
            server = subprocess.Popen(cmd, stdout=log, stderr=log)
            try:
                for _ in range(180):
                    if server.poll() is not None:
                        raise RuntimeError("Server exited. See server log.")
                    try:
                        with urlopen(f"http://127.0.0.1:{args.port}/health", timeout=3) as response:
                            if response.status == 200:
                                break
                    except (URLError, TimeoutError):
                        time.sleep(1)
                else:
                    raise RuntimeError("Server startup timed out")
                for stage, strategy in jobs:
                    subprocess.run([sys.executable, str(ROOT/"code"/"run.py"), stage, model, strategy,
                                    "--port", str(args.port), "--workers", str(args.workers)], check=True)
            finally:
                server.terminate()
                server.wait()
    for model in ("gemma","mamay"):
        evaluate(model,[("val", s) for s in STRATEGIES])
    scores = [(json.loads((OUT/model/s/"val"/"metrics.json").read_text())["accuracy"], model, s)
              for model in ("gemma","mamay") for s in STRATEGIES]
    winner = max(scores, key=lambda x:x[0])
    print("Selected by validation accuracy:", winner, flush=True)
    evaluate(winner[1],[("test",winner[2])])


if __name__ == "__main__":
    main()
