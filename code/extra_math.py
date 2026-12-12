"""Mine additional model-written demonstrations from train only and retest weak groups."""
import argparse
import json
import re
from collections import defaultdict
from difflib import SequenceMatcher
from run import OUT, canonical, read, split
from tools_math import generate, shape

FOLDER = OUT / "tools_v2"


def expressions(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["val", "test"])
    args = parser.parse_args()
    train, val = split()
    lookup = {r["id"]: r for r in train}
    verified = defaultdict(dict)

    def collect(records):
        for rec in records:
            row = lookup[rec["id"]]
            expr = rec["expr"]
            if rec["prediction"] != canonical(row["answer"]) or not re.search(r"[+*/%()-]", expr):
                continue
            key = row["skill"], shape(row)
            verified[key].setdefault(row["statement"], expr)

    for name in ("train", "audit", "refine_train"):
        collect(expressions(FOLDER/(name+".jsonl")))
    missing = defaultdict(list)
    for row in train:
        key = row["skill"], shape(row)
        if len(verified[key]) < 2 and len(missing[key]) < 3:
            missing[key].append(dict(row, check_answer=canonical(row["answer"])))
    jobs = [(row, [], a) for group in missing.values() for row in group for a in range(4, 8)]
    collect(generate(jobs, FOLDER/"extra_train.jsonl").values())
    print("Uncovered groups", [k for k in missing if not verified[k]], flush=True)
    rows = val if args.stage == "val" else read("test.csv")
    jobs = []
    for row in rows:
        key = row["skill"], shape(row)
        if row["skill"] not in TARGETS:
            continue
        matches = sorted((k for k in verified if k[0] == key[0] and verified[k]),
                         key=lambda k: SequenceMatcher(None, key[1], k[1]).ratio(), reverse=True)
        pool = [item for k in matches[:2] for item in verified[k].items()]
        for a in (4, 5, 6):
            offset = a - 4
            examples = (pool[offset:] + pool[:offset])[:3]
            jobs.append((row, examples, a))
    generate(jobs, FOLDER/(args.stage+"_extra.jsonl"))


TARGETS = {"U-LEN", "U-MASS", "U-TIME", "F-REDUCE", "MOTION", "P-PCT", "WORD-2",
           "EQ-ADD-SUB", "EQ-MUL", "G-AREA", "F-MIXED", "N-ROUND", "D-MUL10", "N-DIVTEST"}

if __name__ == "__main__":
    main()
