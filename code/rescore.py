"""Re-score cached model replies after changing the numeric parser."""
import json

from run import OUT, extract, score, split

_, validation = split()
for path in OUT.glob("*/*/val/generations.jsonl"):
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        record["prediction"] = extract(record["reply"])
        records[record["id"]] = record
    if set(records) == {row["id"] for row in validation}:
        score(validation, records, path.parent)
