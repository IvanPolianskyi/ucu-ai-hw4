"""Generate arithmetic practice from sampled integers; no competition questions are used."""
from fractions import Fraction
from random import Random


def generate(count, seed=42):
    rng = Random(seed)
    rows = {}
    while len(rows) < count:
        a, b, c = rng.sample(range(11, 990), 3)
        k = len(rows) % 4
        if k == 0:
            text, answer = f"{a} + {b} − {c} = ?", a+b-c
            if answer <= 0:
                continue
            assert answer+c-b == a
        elif k == 1:
            num, den = a*c, b*c
            text, answer = f"Скороти дріб {num}/{den}.", Fraction(num, den)
            assert answer.numerator * den == answer.denominator * num
        elif k == 2:
            text, answer = f"x + {b} = {a+b}. Знайди x.", a
            assert answer+b == a+b
        else:
            text = f"{a//100},{a%100:02d} + {b//100},{b%100:02d} = ?"
            total = a+b
            answer = f"{total//100}.{total%100:02d}".rstrip("0").rstrip(".")
            assert Fraction(answer) == Fraction(a,100)+Fraction(b,100)
        rows[text] = dict(statement=text,answer=str(answer))
    return list(rows.values())
