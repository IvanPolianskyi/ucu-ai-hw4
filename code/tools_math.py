"""Gemma tool use with demonstrations verified only on the training split."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
import json
import re
import time
from urllib.request import Request, urlopen

from calculator import calculate
from run import OUT, canonical, read, split

HINTS = {
    "N-ROUND": "Use round(n,-1) for tens, round(n,-2) for hundreds, round(n,-3) for thousands.",
    "N-DIVTEST": "Use countdiv(divisor, n1, n2, ...) to count multiples. Put the divisor FIRST, then all eight numbers.",
    "N-GCD": "Use gcd(a,b) for greatest common divisor.",
    "N-LCM": "Use lcm(a,b) for least common multiple.",
    "N-DIVREM": "Use // for integer quotient (неповна частка), % for remainder (остача).",
    "F-MIXED": "For fractional part use (a%b)/b. For whole part use a//b.",
    "F-REDUCE": "Use num(a,b) for reduced numerator (чисельник), den(a,b) for reduced denominator (знаменник), gcd(a,b) for largest common divisor.",
    "G-AREA": "Use sqrt(n) for square root.",
    "AVG": "Use mean(a,b,c,...) with all measurements.",
    "P-PCT": "Decide if you need the percentage of a total or the original total from its part. Percentage means /100.",
    "MOTION": "Distance = speed * time. For objects moving towards each other add their speeds. Check which quantity is unknown.",
    "U-LEN": "1 km = 1000 m, 1 m = 10 dm = 100 cm = 1000 mm. Check target units.",
    "U-MASS": "1 т = 10 ц = 1000 кг. 1 ц = 100 кг. 1 кг = 1000 г.",
    "U-TIME": "1 год = 60 хв, 1 хв = 60 с. Check target units.",
    "EQ-MUL": "Isolate x using inverse operations. Colon is division. If x is the divisor, divide dividend by quotient.",
    "EQ-ADD-SUB": "Isolate x using inverse operations. Pay attention to the position of x.",
    "N-POWER": "Use ** for powers. Superscript ² means **2, ³ means **3.",
}


# Tool signatures demonstrate syntax only. Gemma chooses the operation and operands.
SYNTAX = {
    "N-ROUND": "десятків → round(n,-1)\nсотень → round(n,-2)\nтисяч → round(n,-3)",
    "N-DIVTEST": "кількість кратних d серед a,b,c → countdiv(d,a,b,c)",
    "N-GCD": "НСД → gcd(a,b)",
    "N-LCM": "НСК → lcm(a,b)",
    "AVG": "середнє → mean(a,b,c)",
    "F-REDUCE": "чисельник → num(a,b)\nзнаменник → den(a,b)\nна яке найбільше число → gcd(a,b)",
    "F-MIXED": "ціла частина → a//b\nдробова частина → (a%b)/b",
}


def shape(row):
    return re.sub(r"[0-9]+", "#", row["statement"])


REFINE = {
    "U-LEN": "1 км = 1000 м. 1 м = 10 дм = 100 см = 1000 мм. 1 дм = 10 см = 100 мм. 1 см = 10 мм.",
    "U-MASS": "1 т = 10 ц. 1 ц = 100 кг. 1 т = 1000 кг. 1 кг = 1000 г. Центнер позначається ц.",
    "U-TIME": "1 год = 60 хв. 1 хв = 60 с. 1 год = 3600 с.",
    "F-REDUCE": SYNTAX["F-REDUCE"],
}


def ask(job):
    row, examples, attempt = job
    instruction = ("Translate this Ukrainian math problem into ONE unevaluated Python arithmetic expression "
                   "that computes exactly the requested answer. Copy the original numbers. Use + - * / // % ** "
                   "and parentheses. Colon means division. Use a decimal point for decimal commas. "
                   "No variables, no explanation, no equals sign. Do not calculate mentally. "
                   + HINTS.get(row["skill"], ""))
    if row["skill"] in SYNTAX:
        instruction = ("Вибери правильний виклик калькулятора. Поверни ТІЛЬКИ один вираз за зразком, "
                       "підстав числа з умови замість букв. Без пояснень.\n" + SYNTAX[row["skill"]])
    if attempt > 0 and row["skill"] in REFINE:
        instruction = ("Ти пишеш один вираз для точного калькулятора. Копіюй числа без змін. "
                       "Не виконуй жодних обчислень самостійно. " + REFINE[row["skill"]])
        if row["skill"] == "F-REDUCE":
            instruction += " Передай у функцію ОБИДВА ПОЧАТКОВІ числа без попереднього скорочення."
        else:
            instruction += (" Зверни увагу на цільову одиницю. Якщо величина вже в потрібних одиницях, "
                            "залиш її без змін. Покажи всі множення і ділення символами * та /.")
    if attempt >= 4:
        instruction = ("Напиши один точний математичний вираз для калькулятора. "
                       "Копіюй числа з умови без змін, не обчислюй проміжні результати. "
                       "Використовуй дужки навколо суми перед множенням або діленням. "
                       "Поверни лише вираз, без знака рівності або пояснення. "
                       + SYNTAX.get(row["skill"], REFINE.get(row["skill"], HINTS.get(row["skill"], ""))))
        if "check_answer" in row:
            instruction += (" Це навчальний приклад. Для перевірки значення виразу має бути "
                            + row["check_answer"] + ". Покажи операції з початковими числами.")
    demos = "".join(f"\n{q}\nExpression: {e}\n" for q, e in examples)
    prompt = ("<start_of_turn>user\n" + instruction + demos + "\n" + row["statement"]
              + "<end_of_turn>\n<start_of_turn>model\nExpression:")
    if not attempt and row["skill"] not in SYNTAX:
        prompt += " "
    body = dict(prompt=prompt, temperature=0 if attempt < 2 else 0.45,
                seed=42+attempt, n_predict=96, stop=["\n", "<end_of_turn>", "="], cache_prompt=True)
    request = Request("http://127.0.0.1:8134/completion", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    for retry in range(3):
        try:
            with urlopen(request, timeout=300) as response:
                expr = json.load(response)["content"].strip().strip("`").strip()
            break
        except OSError:
            if retry == 2:
                raise
            time.sleep(3)
    if attempt >= 4:
        expr = expr.split("→")[-1].strip()
    try:
        answer = calculate(expr)
    except (ArithmeticError, ValueError, TypeError, SyntaxError, RecursionError):
        answer = None
    return dict(id=row["id"], expr=expr, prediction=answer, attempt=attempt)


def generate(jobs, path):
    cache = {}
    if path.exists():
        for line in path.read_text(encoding="utf8").splitlines():
            rec = json.loads(line)
            cache[rec["id"], rec["attempt"]] = rec
    pending = [job for job in jobs if (job[0]["id"], job[2]) not in cache]
    with path.open("a", encoding="utf8") as file, ThreadPoolExecutor(24) as pool:
        for i, rec in enumerate(pool.map(ask, pending), 1):
            cache[rec["id"], rec["attempt"]] = rec
            file.write(json.dumps(rec, ensure_ascii=False) + "\n")
            file.flush()
            if i % 100 == 0 or i == len(pending):
                print(path.name, i, "/", len(pending), time.strftime("%H:%M:%S"), flush=True)
    return cache


def refine(train, rows, folder, stage):
    # For unit conversions, even a close verbal match can require a different scale.
    training = [r for r in train if r["skill"] in REFINE]
    bank = generate([(r, [], a) for a in (1, 2, 3) for r in training], folder/"refine_train.jsonl")
    demos = defaultdict(list)
    for r in training:
        for a in (1, 2, 3):
            rec = bank[r["id"], a]
            if rec["prediction"] == canonical(r["answer"]) and re.search(r"[+*/%()-]", rec["expr"]):
                demos[shape(r)].append((r["statement"], rec["expr"]))
                break
    jobs = []
    for r in rows:
        if r["skill"] not in REFINE:
            continue
        pool = demos[shape(r)]
        for a in (1, 2, 3):
            examples = (pool[a-1:] + pool[:a-1])[:2] if a != 2 else []
            jobs.append((r, examples, a))
    generate(jobs, folder/(stage+".jsonl"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["val", "test", "audit"])
    parser.add_argument("--refine", action="store_true", help="Vote on unit conversions and fraction reduction")
    args = parser.parse_args()
    train, val = split()
    folder = OUT / "tools_v2"
    folder.mkdir(parents=True, exist_ok=True)
    if args.refine and args.stage == "audit":
        parser.error("Audit excludes demonstrations from the first pass only")
    if args.refine:
        refine(train, val if args.stage == "val" else read("test.csv"), folder, args.stage)
        return
    counts = Counter()
    samples = []
    for row in train:
        key = row["skill"], shape(row)
        counts[key] += 1
        if counts[key] <= 3:
            samples.append((row, [], 0))
    bank = generate(samples, folder/"train.jsonl")
    demos = defaultdict(list)
    for row, _, _ in samples:
        rec = bank[row["id"], 0]
        if rec["prediction"] == canonical(row["answer"]) and re.search(r"[+*/%()-]", rec["expr"]):
            demos[row["skill"]].append((shape(row), row["statement"], rec["expr"]))
    print("Verified demonstrations", sum(map(len, demos.values())), flush=True)
    rows = val if args.stage == "val" else read("test.csv")
    if args.stage == "audit":
        used = {r["statement"].strip() for r, _, _ in samples}
        rows = [r for r in train if r["statement"].strip() not in used]
    jobs = []
    for row in rows:
        query = shape(row)
        matches = sorted(demos[row["skill"]], key=lambda d: SequenceMatcher(None, query, d[0]).ratio(), reverse=True)
        examples = [(q, e) for _, q, e in matches[:2]]
        jobs.append((row, examples, 0))
    results = generate(jobs, folder/(args.stage+".jsonl"))
    if args.stage in ("val", "audit"):
        for skill in sorted(set(r["skill"] for r in rows)):
            group = [r for r in rows if r["skill"] == skill]
            print(skill, sum(results[r["id"],0]["prediction"] == canonical(r["answer"]) for r in group), len(group))
        print("Correct", sum(results[r["id"],0]["prediction"] == canonical(r["answer"]) for r in rows), len(rows))


if __name__ == "__main__":
    main()
