"""Validate calculator outputs and merge missing predictions with the Gemma baseline."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from calculator import calculate
from fallback import records
from run import OUT, canonical, read, score, split, submission


def read_programs(path, rows):
    votes = {r["id"]: {} for r in rows}
    seen = set()
    for line in path.read_text(encoding="utf8").splitlines():
        rec = json.loads(line)
        key = rec["id"], rec["attempt"]
        if key in seen or rec["id"] not in votes:
            raise ValueError("Duplicate or unknown result")
        seen.add(key)
        if rec["prediction"] is not None:
            if calculate(rec["expr"]) != rec["prediction"]:
                raise ValueError("Calculator mismatch")
            votes[rec["id"]][rec["attempt"]] = rec["prediction"]
    if not all((i, 0) in seen for i in votes):
        raise ValueError("Incomplete model run")
    return votes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["val", "test"])
    p.add_argument("--programs", type=Path, default=OUT/"tools_v2")
    p.add_argument("--baseline", type=Path, default=OUT/"gemma")
    p.add_argument("--csv", type=Path)
    p.add_argument("--rank", action="store_true")
    args = p.parse_args()
    if args.stage == "val":
        _, rows = split()
        primary = records(args.baseline/"reason/val/generations.jsonl")
        direct = records(args.baseline/"direct/val/generations.jsonl")
        base = {i: pred["prediction"] or direct[i]["prediction"] for i, pred in primary.items()}
    else:
        rows = read("test.csv")
        path = args.csv or args.baseline/"reason-direct/test/submission.csv"
        with path.open(encoding="utf-8-sig") as f:
            base = {r["id"]: r["answer"] for r in csv.DictReader(f)}
    if set(base) != {r["id"] for r in rows}:
        raise ValueError("Baseline ID mismatch")
    votes = read_programs(args.programs/(args.stage+".jsonl"), rows)
    merged = {}
    for i, options in votes.items():
        prediction = options.get(0, base[i])
        if len(options) > 1:
            # Prefer the targeted majority. Fall back to the initial model on ties.
            votes_for_retry = Counter(a for k, a in options.items() if k)
            if votes_for_retry:
                winner, count = votes_for_retry.most_common(1)[0]
                if count >= 2:
                    prediction = winner
        if prediction is None or canonical(prediction) != prediction:
            raise ValueError("Non-canonical prediction")
        merged[i] = dict(prediction=prediction, reply=json.dumps(options))
    if args.rank:
        from rank_math import rerank
        rerank(args.programs, args.stage, rows, merged)
    folder = OUT/"gemma"/("ranked" if args.rank else "calculator")/args.stage
    folder.mkdir(parents=True, exist_ok=True)
    print("Fallbacks", sum(0 not in v for v in votes.values()))
    print("Changes", sum(r["prediction"] != base[i] for i, r in merged.items()))
    if args.stage == "val":
        score(rows, merged, folder)
    else:
        submission(rows, merged, folder)


if __name__ == "__main__":
    main()
