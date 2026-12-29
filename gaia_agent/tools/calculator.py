"""Small exact calculator for arithmetic on known facts, with no executable input."""

import ast
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction
import operator
import re


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_SYNTAX = "Use plain decimals, parentheses, + - * / and optionally round or round_even with two arguments."
_DECIMAL = r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
# Shared with the action schema. The AST checks below enforce the actual grammar.
EXPRESSION_PATTERN = r"^(?:[0-9.()+*/ ,×÷−-]|round(?:_even)?)+$"

GUIDE = """Get any missing operands from the required sources, then use calculate
with the whole expression in text. Establish what ONE requested answer unit represents.
For grouped units divide a base-unit total by the group size before rounding.
Skip conversion if the inputs already use that scale. Rounding to a multiple
keeps the original units. round(value, places) accepts negative places.
Exact ties round away from zero. Use round_even only if explicitly required.
For a sum, include each selected source amount once per occurrence.
An intermediate fraction cannot serve as a requested integer or decimal.
If the expression is impractical or needs another method, use replan when available."""

OBSERVE = """This task still requires a source observation. Choose one reader
or retrieval action to establish the operands. Calculation is deferred until
the requested evidence is available."""


def _round_half_away(value: Fraction, places: int) -> Fraction:
    """Round the magnitude to an integral number of steps, then restore its sign."""
    step = Fraction(10) ** -places
    whole, remainder = divmod(abs(value), step)
    if 2 * remainder >= step:
        whole += 1
    return (-whole if value < 0 else whole) * step


def _value(node, text: str) -> Fraction:
    """Interpret only the allowlisted arithmetic tree. Preserve decimal spelling exactly."""
    if isinstance(node, ast.Constant):
        token = ast.get_source_segment(text, node)
        if re.fullmatch(_DECIMAL, token):
            return Fraction(token)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _value(node.operand, text)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_value(node.left, text), _value(node.right, text))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"round", "round_even"}
            and len(node.args) == 2 and not node.keywords):
        places = _value(node.args[1], text)
        if places.denominator == 1 and -30 <= places <= 30:
            value = _value(node.args[0], text)
            return (round(value, int(places)) if node.func.id == "round_even"
                    else _round_half_away(value, int(places)))
    raise ValueError(_SYNTAX)


def _parse(expression: str):
    """Bound the expression itself. AST markers such as Add cost no extra work."""
    text = expression.strip().replace("−", "-").replace("×", "*").replace("÷", "/")
    if len(text) > 512 or not re.fullmatch(EXPRESSION_PATTERN, text):
        raise ValueError(_SYNTAX)
    try:
        tree = ast.parse(text, mode="eval").body
    except (SyntaxError, RecursionError):
        raise ValueError(_SYNTAX) from None
    if sum(isinstance(n, ast.expr) for n in ast.walk(tree)) > 128:
        raise ValueError("Use Python on the original inputs or split the expression into smaller calculations.")
    if not any(isinstance(n, (ast.BinOp, ast.Call)) for n in ast.walk(tree)):
        raise ValueError("Supply the arithmetic operation on the input facts, not a bare result.")
    return text, tree


def sum_terms(expression: str) -> tuple[Fraction, ...]:
    """Extract signed literal amounts from a validated sum. Other operations have no flat inventory."""
    text, tree = _parse(expression)
    if not isinstance(tree, ast.BinOp) or not isinstance(tree.op, ast.Add):
        return ()
    amounts = []
    pending = [tree]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            pending.extend((node.right, node.left))
        elif isinstance(node, ast.Constant) or (isinstance(node, ast.UnaryOp)
                                               and isinstance(node.operand, ast.Constant)):
            amounts.append(_value(node, text))
        else:
            return ()
    return tuple(amounts)


def same_amounts(terms, observations: list[str]) -> bool:
    """Ignore order and decimal spelling, while preserving signs and duplicate amounts."""
    if len(terms) != len(observations) or any(
        len(v) > 512 or not re.fullmatch(r"[+-]?" + _DECIMAL, v.strip()) for v in observations
    ):
        return False
    return Counter(terms) == Counter(Fraction(v.strip()) for v in observations)


def calculate(expression: str) -> str:
    """Evaluate one bounded expression. Return repeating decimals as exact fractions.

    Rounding is explicit. Exact ties round away from zero by default or to
    even with round_even. No variable lookup, attribute access, exponentiation,
    Python evaluation or network calls.
    """
    text, tree = _parse(expression)
    try:
        result = _value(tree, text)
    except ZeroDivisionError:
        raise ValueError("Division by zero. Check the denominator.") from None
    if result.denominator == 1:
        return str(result.numerator)
    with localcontext() as context:
        context.prec = 1024
        decimal = Decimal(result.numerator) / Decimal(result.denominator)
        return format(decimal, "f") if Fraction(decimal) == result else str(result)
