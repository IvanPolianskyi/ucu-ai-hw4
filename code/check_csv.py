"""Check final CSV against the competition schema before delivering a copy."""
import argparse
import csv
from pathlib import Path
from shutil import copyfile

from run import OUT, canonical, read


def validate(path):
    expected = [r["id"] for r in read("sample_submission.csv")]
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["id", "answer"]:
            raise ValueError("Unexpected columns")
        rows = list(reader)
    if len(set(expected)) != 3561 or len(rows) != 3561 or [r["id"] for r in rows] != expected:
        raise ValueError("Missing, duplicate or out-of-order IDs")
    if any(None in r or not r["answer"] or canonical(r["answer"]) != r["answer"] for r in rows):
        raise ValueError("Invalid numeric answer or extra column")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=["calculator", "ranked"])
    variant = parser.parse_args().variant
    source = OUT/"gemma"/variant/"test/submission.csv"
    destination = Path("HW4_Gemma_Tools.csv" if variant == "calculator" else "HW4_Gemma_Ranked.csv")
    validate(source)
    copyfile(source, destination)
    print(destination, validate(destination), "verified rows")
