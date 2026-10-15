import pytest

from src.calculator import calculate, evaluate


def test_the_e7_arithmetic_failures_come_out_right():
    # Lockheed 2-year CAGR: the model rounded the ratio to 1.009 and got 0.5%
    assert round(evaluate("((65984 / 65398) ** 0.5 - 1) * 100"), 1) == 0.4
    # MGM 3-year average capex %: the model rounded each year first and got 7.8%
    assert round(evaluate("(1486843 / 11763096 + 739006 / 12899672 + 270579 / 5162082) / 3 * 100"), 1) == 7.9


def test_functions_and_operators():
    assert evaluate("round(sqrt(16) + abs(-2) + max(1, 3) - min(4, 5), 2)") == 5
    assert evaluate("-(7 % 4) ** 2") == -9


@pytest.mark.parametrize("expression", [
    "__import__('os').system('echo hi')",   # no names, no attribute access
    "open('x')",
    "(1).real",
    "[1, 2]",
    "'a' * 3",
    "10 ** 1000",                            # would tie up the process
])
def test_rejects_anything_but_arithmetic(expression):
    assert calculate.invoke({"expression": expression}).startswith("error")


def test_errors_go_back_to_the_model_as_text():
    assert calculate.invoke({"expression": "1 / 0"}).startswith("error")
    assert calculate.invoke({"expression": "65,984 / 65,398"}).startswith("error")   # separators
    assert calculate.invoke({"expression": "2 * 3"}) == "6"
