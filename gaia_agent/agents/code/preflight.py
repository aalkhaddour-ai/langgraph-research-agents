"""Reject definite contract mistakes without importing or executing generated code."""

import ast


def _plain_result(value):
    """Recognize unwrapped values without guessing what user-defined methods return."""
    if value is None or isinstance(value, (ast.Constant, ast.JoinedStr, ast.List, ast.Tuple, ast.Set,
                                            ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        return True
    if isinstance(value, ast.IfExp):
        return _plain_result(value.body) or _plain_result(value.orelse)
    # A literal separator binds str.join or bytes.join. A method of the
    # same name on an arbitrary object may legitimately return a dictionary.
    return (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
            and value.func.attr == "join" and isinstance(value.func.value, ast.Constant)
            and isinstance(value.func.value.value, (str, bytes)))


def contract_issue(code: str) -> str:
    """Check the host entry point and explicit returns. Runtime checks remain authoritative."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return "Invalid Python syntax. Supply a complete solve(inputs) definition."
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "solve"]
    if len(functions) != 1:
        return "Define exactly one synchronous solve(inputs) function."
    fn = functions[0]
    args = fn.args
    if len(args.posonlyargs + args.args) != 1 or any(v is None for v in args.kw_defaults):
        return "solve must accept one positional input dictionary without other required arguments."

    def walk(node):
        # A definition binds its name in solve, but its body has a different
        # scope. Keep methods, nested returns and deeper locals out of this check.
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        for child in ast.iter_child_nodes(node):
            yield from walk(child)

    returns = []
    for stmt in fn.body:
        for node in walk(stmt):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in {"answer", "need", "revise"}:
                return (f"Line {node.lineno} redefines the supplied {node.name} helper. "
                        "Remove the local definition and call the host helper directly.")
            if isinstance(node, ast.Return):
                returns.append(node)
    if not returns:
        return "solve has no return. Return the result of answer, need or revise."
    for stmt in returns:
        value = stmt.value
        if _plain_result(value):
            return f"Line {stmt.lineno} returns a raw value. Wrap the computed value in answer(...) and return it."
        if isinstance(value, ast.Dict) and all(isinstance(k, ast.Constant) for k in value.keys):
            keys = {k.value for k in value.keys}
            if not keys <= {"answer", "request", "problem", "facts", "evidence"} or not keys.intersection(
                    {"answer", "request", "problem"}):
                return f"Line {stmt.lineno} has invalid result fields. Return a host helper result."
    if isinstance(fn.body[-1], (ast.Expr, ast.Assign, ast.Pass, ast.AnnAssign)):
        return "solve can discard its last result. Return the helper result to the caller."
    return ""
