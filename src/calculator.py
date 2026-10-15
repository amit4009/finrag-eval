"""
src/calculator.py -- the arithmetic tool the generator can call (E8).

Why: on the E7 baseline, 3 of the 5 numeric questions the generator gets wrong
have the right page AND the right inputs, and fail on arithmetic -- a ratio
rounded to 1.009 before a square root, yearly percentages rounded before they
are averaged, days computed a few hundredths off. A language model is a poor
calculator; a calculator isn't.

calculate(expression) evaluates plain arithmetic: numbers, + - * / ** %,
parentheses, and round / abs / sqrt / min / max. It walks the parsed AST and
never calls eval(), so the model can't run code through it.

    calculate("(65984 / 65398) ** 0.5 - 1")   -> "0.004470..."
"""

import ast
import math
import operator

from langchain_core.tools import tool

_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"round": round, "abs": abs, "sqrt": math.sqrt, "min": min, "max": max}
MAX_EXPONENT = 100            # (a ** 1e9) would hang the process


def evaluate(expression: str) -> float:
    """Evaluate an arithmetic expression; ValueError on anything else."""
    return _eval(ast.parse(expression.strip(), mode="eval").body)


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ValueError("exponent too large")
        return _BINARY[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _FUNCS and not node.keywords:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError(f"not allowed in a calculation: {ast.dump(node)[:60]}")


@tool
def calculate(expression: str) -> str:
    """Evaluate an arithmetic expression and return the exact result.

    Use plain numbers with no thousands separators, currency signs or units, e.g.
    "(1486843 / 11763096 + 739006 / 12899672) / 2 * 100". Supports + - * / ** %,
    parentheses, round(x, n), abs, sqrt, min and max.
    """
    try:
        result = evaluate(expression)
    except (ValueError, SyntaxError, TypeError, ZeroDivisionError, OverflowError) as e:
        return f"error: {e}"
    if isinstance(result, complex):
        return "error: complex result"
    return repr(result)
