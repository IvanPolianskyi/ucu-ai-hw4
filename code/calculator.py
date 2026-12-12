"""Evaluate a bounded arithmetic language. Never execute generated Python."""
import ast
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
import math
import operator

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
       ast.Mod: operator.mod, ast.Pow: operator.pow}


def integer(value):
    if int(value) != value:
        raise ValueError("Expected integer")
    return int(value)


def function(name, args):
    if name in ("gcd", "lcm", "isqrt", "sqrt"):
        op = {"gcd": math.gcd, "lcm": math.lcm, "sqrt": math.isqrt, "isqrt": math.isqrt}[name]
        return op(*map(integer, args))
    if name == "countdiv":
        divisor, *numbers = map(integer, args)
        return sum(n % divisor == 0 for n in numbers)
    if name == "round":
        value, digits = map(integer, args)
        if abs(digits) > 10:
            raise ValueError
        return int(Decimal(value).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))
    if name == "mean":
        return sum(args) / len(args)
    if name in ("num", "den"):
        a, b = args
        ratio = a / b
        return ratio.numerator if name == "num" else ratio.denominator
    if name == "abs":
        return abs(*args)
    raise ValueError("Unsupported function")


def calculate(source):
    source = source.strip().replace("×", "*").replace("−", "-").replace("^", "**")
    if len(source) > 300:
        raise ValueError
    tree = ast.parse(source, mode="eval")
    if len(list(ast.walk(tree))) > 120:
        raise ValueError

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            token = ast.get_source_segment(source, node)
            if not token.replace(".", "", 1).isdigit() or len(token) > 20:
                raise ValueError
            value = Fraction(token)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            value = -visit(node.operand)
        elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and not 0 <= integer(b) <= 10:
                raise ValueError
            value = OPS[type(node.op)](a, b)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            value = function(node.func.id, [visit(a) for a in node.args])
        else:
            raise ValueError("Unsupported syntax")
        value = Fraction(value)
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > 128:
            raise ValueError
        return value

    result = visit(tree.body)
    if result.denominator == 1 or "." not in source:
        return str(result)
    return format(Decimal(result.numerator) / Decimal(result.denominator), "f").rstrip("0").rstrip(".")
