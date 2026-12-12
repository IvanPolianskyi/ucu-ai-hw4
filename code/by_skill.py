"""Publish aggregate validation results only. No problem text or IDs leave runs/."""
import argparse
from collections import Counter
import csv
from pathlib import Path

from run import OUT, save_csv, split


def compare(base, tools):
    _, val = split()
    skills = {r["id"]: r["skill"] for r in val}
    sizes = Counter(skills.values())
    rows = {s: dict(skill=s, total=n) for s, n in sorted(sizes.items())}
    names = ["gemma/direct", "gemma/few", "gemma/reason", "gemma/reason-direct",
             "mamay/direct", "mamay/few", "mamay/reason", "mamay-lora", "mamay-lora-synthetic",
             "gemma/calculator", "gemma/ranked"]
    errors = {}
    for name in names:
        source = tools if name in names[-2:] else base
        with (source/name/"val/errors.csv").open(encoding="utf-8-sig") as f:
            records = list(csv.DictReader(f))
        ids = {r["id"] for r in records}
        if len(ids) != len(records) or any(skills[r["id"]] != r["skill"] for r in records):
            raise ValueError("Mismatched validation errors")
        errors[name] = ids
        wrong = Counter(skills[i] for i in ids)
        for s, n in sizes.items():
            rows[s][name] = f"{(n-wrong[s])/n:.4f}"
    save_csv(OUT/"by_skill.csv", rows.values(), ["skill", "total"]+names)
    before, after = errors["mamay-lora"], errors["mamay-lora-synthetic"]
    print("Fixed by synthetic data:", Counter(skills[i] for i in before-after))
    print("New errors:", Counter(skills[i] for i in after-before))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=OUT)
    p.add_argument("--tools", type=Path, default=OUT)
    args = p.parse_args()
    compare(args.base, args.tools)
