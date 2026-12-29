"""Safe calculator: reads the expression as a syntax tree and allows only arithmetic (no eval)."""
import ast
import math
import operator

MAX_LENGTH = 200
MAX_POWER = 1000
MAX_VALUE = 1e100

OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.UAdd: operator.pos, ast.USub: operator.neg,
}
FUNCTIONS = {"sqrt": math.sqrt, "abs": abs, "exp": math.exp, "log": math.log, "log10": math.log10}
CONSTANTS = {"pi": math.pi, "e": math.e}


def _compute(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = node.value
    elif isinstance(node, ast.Name) and node.id in CONSTANTS:
        value = CONSTANTS[node.id]
    elif isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
        value = OPERATORS[type(node.op)](_compute(node.operand))
    elif isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        left, right = _compute(node.left), _compute(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_POWER:
            raise ValueError("power too large")
        value = OPERATORS[type(node.op)](left, right)
    elif (
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id in FUNCTIONS and len(node.args) == 1 and not node.keywords
    ):
        value = FUNCTIONS[node.func.id](_compute(node.args[0]))
    else:
        raise ValueError(
            "only numbers, + - * / // % **, parentheses, pi, e and "
            f"{', '.join(FUNCTIONS)} are allowed. Write decimals with a dot"
        )
    if isinstance(value, complex) or not abs(value) <= MAX_VALUE:  # also catches nan
        raise ValueError("result is not a usable number")
    return value


def calculate(expression: str) -> str:
    """Return the result as text. Raises ValueError with a readable reason."""
    if len(expression) > MAX_LENGTH:
        raise ValueError("expression too long")
    text = expression.strip().replace("^", "**").replace("×", "*").replace("÷", "/")
    try:
        value = _compute(ast.parse(text, mode="eval").body)
    except SyntaxError:
        raise ValueError("this is not a valid arithmetic expression") from None
    except ZeroDivisionError:
        raise ValueError("division by zero") from None
    except OverflowError:
        raise ValueError("result is too large") from None
    return str(value) if isinstance(value, int) else f"{value:.10g}"
