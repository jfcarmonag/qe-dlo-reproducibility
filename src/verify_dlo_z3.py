"""Z3 translation used in the study."""
from __future__ import annotations

import json
import sys
from pathlib import Path

try:
    from src.dlo_core import (
        And,
        Bool,
        Equal,
        Exists,
        ForAll,
        Formula,
        Implies,
        Less,
        Not,
        Or,
        free_variables,
        parse_formula,
    )
except ModuleNotFoundError:
    from dlo_core import (  # type: ignore
        And,
        Bool,
        Equal,
        Exists,
        ForAll,
        Formula,
        Implies,
        Less,
        Not,
        Or,
        free_variables,
        parse_formula,
    )


def _load_z3():
    try:
        import z3
    except ModuleNotFoundError as error:
        raise RuntimeError("Z3 verification requires `pip install z3-solver`") from error
    return z3


def ast_to_z3(formula: Formula, z3_module=None, env=None):
    """Translate the canonical AST to a Z3 expression."""

    z3 = z3_module or _load_z3()
    env = {} if env is None else env

    def variable(name: str):
        if name not in env:
            env[name] = z3.Real(name)
        return env[name]

    if isinstance(formula, Bool):
        return z3.BoolVal(formula.value)
    if isinstance(formula, Less):
        return variable(formula.left.name) < variable(formula.right.name)
    if isinstance(formula, Equal):
        return variable(formula.left.name) == variable(formula.right.name)
    if isinstance(formula, Not):
        return z3.Not(ast_to_z3(formula.body, z3, env))
    if isinstance(formula, And):
        return z3.And(*(ast_to_z3(part, z3, env) for part in formula.parts))
    if isinstance(formula, Or):
        return z3.Or(*(ast_to_z3(part, z3, env) for part in formula.parts))
    if isinstance(formula, Implies):
        return z3.Implies(ast_to_z3(formula.left, z3, env), ast_to_z3(formula.right, z3, env))
    if isinstance(formula, (Exists, ForAll)):
        bound = z3.Real(formula.variable.name)
        nested_env = dict(env)
        nested_env[formula.variable.name] = bound
        body = ast_to_z3(formula.body, z3, nested_env)
        return z3.Exists([bound], body) if isinstance(formula, Exists) else z3.ForAll([bound], body)
    raise TypeError(formula)
