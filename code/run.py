import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "runs"
STRATEGIES = {
    "direct": "Подай лише кінцеву відповідь.",
    "reason": "Коротко запиши обчислення. Перевір результат.",
    "few": "Орієнтуйся на формат наведених прикладів. Подай лише кінцеву відповідь.",
}
FORMAT = "Останній рядок: Відповідь: <число>. Збережи потрібний тип числа: ціле, десяткове або скорочений звичайний дріб."


def read(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids) or "" in ids:
        raise ValueError(f"Invalid IDs in {name}")
    return rows


def save_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def split():
    groups = defaultdict(list)
    for row in read("train.csv"):
        groups[row["skill"]].append(row)
    fit, val = [], []
    for skill, rows in sorted(groups.items()):
        rows.sort(key=lambda r: hashlib.sha256(("ucu2026/" + r["id"]).encode()).digest())
        n = min(max(1, round(len(rows) * .1)), len(rows) - 1)
        val.extend(rows[:n])
        fit.extend(rows[n:])
    held = {r["statement"].strip() for r in val}
    return [r for r in fit if r["statement"].strip() not in held], val


def canonical(s):
    s = str(s).strip().replace("−", "-").replace(",", ".")
    s = re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}(?:\D|$))", "", s)
    if re.fullmatch(r"[+-]?\d+\s*/\s*\d+", s):
        try:
            return str(Fraction(s.replace(" ", "")))
        except (ValueError, ZeroDivisionError):
            return None
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", s):
        value = format(Decimal(s), "f")
        if "." in value:
            value = value.rstrip("0").rstrip(".")
        return "0" if Decimal(value) == 0 else value
    return None


def extract(reply):
    last = reply.strip().splitlines()[-1:] or [""]
    s = re.split(r"відповідь\s*:", last[0], flags=re.I)[-1]
    s = s.strip().strip("*$`").strip().removesuffix(".").strip()
    value = canonical(s)
    if value is not None:
        return value
    # A single numeric answer followed by a unit, never a number from working.
    unit = r"(?:[%₴°]|[а-яіїєґА-ЯІЇЄҐ]+[²³]?(?:/[а-яіїєґА-ЯІЇЄҐ]+)?)"
    match = re.fullmatch(r"([+-]?[\d][\d .,\u00a0\u202f/]*?)\s*" + unit, s)
    if match:
        s = match[1].strip()
    mixed = re.fullmatch(r"(-?)(\d+)\s+(\d+)/(\d+)", s)
    if mixed:
        sign, whole, numerator, denominator = mixed.groups()
        if 0 < int(numerator) < int(denominator):
            return str((-1 if sign else 1) * (int(whole) + Fraction(int(numerator),int(denominator))))
    return canonical(s)


def prompt(row, strategy, fit):
    examples = ""
    if strategy == "few":
        pool = [r for r in fit if r["skill"] == row["skill"]]
        for r in (pool + [r for r in fit if r["skill"] != row["skill"]])[:3]:
            examples += r["statement"] + "\nВідповідь: " + canonical(r["answer"]) + "\n\n"
    return STRATEGIES[strategy] + " " + FORMAT + "\n\n" + examples + row["statement"]


def infer(item, args, fit):
    msg = prompt(item, args.strategy, fit)
    body = {"prompt": "<start_of_turn>user\n" + msg + "<end_of_turn>\n<start_of_turn>model\n",
            "temperature": 0, "n_predict": 200 if args.strategy == "reason" else 64,
            "stop": ["<end_of_turn>"], "cache_prompt": True}
    req = Request(f"http://127.0.0.1:{args.port}/completion", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=600) as response:
        reply = json.load(response)["content"]
    return {"id": item["id"], "reply": reply, "prediction": extract(reply)}


def score(rows, results, folder):
    skills = defaultdict(list)
    errors = []
    for r in rows:
        pred = results[r["id"]]["prediction"]
        gold = canonical(r["answer"])
        if gold is None:
            raise ValueError("Unexpected gold format for ID " + r["id"])
        skills[r["skill"]].append(pred == gold)
        if pred != gold:
            known = [canonical(e["value"]) for e in json.loads(r["typical_errors"])]
            category = "invalid" if pred is None else "listed_error" if pred in known else "other"
            errors.append(dict(id=r["id"], skill=r["skill"], gold=gold, predicted=pred,
                               category=category, statement=r["statement"], reply=results[r["id"]]["reply"]))
    save_csv(folder / "skills.csv", (dict(skill=k, correct=sum(v), total=len(v), accuracy=sum(v)/len(v))
             for k, v in sorted(skills.items())), ["skill", "correct", "total", "accuracy"])
    save_csv(folder / "errors.csv", errors, ["id","skill","gold","predicted","category","statement","reply"])
    summary = dict(total=len(rows), correct=len(rows)-len(errors), accuracy=1-len(errors)/len(rows),
                   errors=dict(Counter(e["category"] for e in errors)))
    (folder / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["val","test"])
    p.add_argument("model", choices=["gemma","mamay"])
    p.add_argument("strategy", choices=STRATEGIES)
    p.add_argument("--port", type=int, default=8134)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    with urlopen(f"http://127.0.0.1:{args.port}/v1/models") as resp:
        served = [model["id"] for model in json.load(resp)["data"]]
    if args.model not in served:
        raise ValueError(f"Start server with correct --alias. Available: {served}")
    fit, val = split()
    rows = val if args.stage == "val" else read("test.csv")
    folder = OUT / args.model / args.strategy / args.stage
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / "generations.jsonl"
    records = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            rec["prediction"] = extract(rec["reply"])
            records[rec["id"]] = rec
    pending = [r for r in rows if r["id"] not in records]
    with cache.open("a", encoding="utf-8") as file, ThreadPoolExecutor(args.workers) as pool:
        for rec in pool.map(lambda r: infer(r, args, fit), pending):
            rec["prediction"] = extract(rec["reply"])
            records[rec["id"]] = rec
            file.write(json.dumps(rec, ensure_ascii=False) + "\n")
            file.flush()
    if args.stage == "val":
        score(rows, records, folder)
    else:
        submission(rows, records, folder)


def submission(rows, records, folder):
    sample = read("sample_submission.csv")
    if len(sample) != 3561 or {r["id"] for r in sample} != {r["id"] for r in rows}:
        raise ValueError("Competition ID mismatch")
    if all(records[r["id"]]["prediction"] is None for r in rows):
        raise ValueError("All generations failed parsing")
    save_csv(folder / "submission.csv", (dict(id=r["id"], answer=records[r["id"]]["prediction"] or "0")
             for r in sample), ["id","answer"])


if __name__ == "__main__":
    main()
