"""A finite arithmetic language for the local calculator."""

import ast
import operator
from math import isfinite

from .contracts import MAX_MAGNITUDE, CalculateInput

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _evaluate(node: ast.expr, depth: int) -> float:
    if depth > 12:
        raise ValueError("expression_depth")
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = float(node.value)
    elif isinstance(node, ast.BinOp) and (operation := _BINARY.get(type(node.op))):
        value = operation(
            _evaluate(node.left, depth + 1), _evaluate(node.right, depth + 1)
        )
    elif isinstance(node, ast.UnaryOp) and (unary := _UNARY.get(type(node.op))):
        value = unary(_evaluate(node.operand, depth + 1))
    else:
        raise ValueError("expression_node")
    if not isfinite(value) or abs(value) > MAX_MAGNITUDE:
        raise ValueError("expression_magnitude")
    return value


def calculate(expression: str) -> float:
    expression = CalculateInput(expression=expression).expression.strip()
    # Bound grouping and operation count independently of the evaluated AST depth.
    if expression.count("(") > 16:
        raise ValueError("expression_grouping")
    try:
        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 40:
            raise ValueError("expression_size")
        return _evaluate(tree.body, 0)
    except (SyntaxError, ArithmeticError) as exc:
        raise ValueError("invalid_arithmetic") from exc
