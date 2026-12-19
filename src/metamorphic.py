"""Metamorphic DLO variants for renaming and commutative reordering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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
    Var,
    all_variables,
    parse_formula,
    render,
)


def permute_commutative(formula: Formula, variant: int = 1, depth: int = 0) -> Formula:
    """Reorder every conjunction/disjunction without changing its semantics."""

    if isinstance(formula, (Bool, Less, Equal)):
        return formula
    if isinstance(formula, Not):
        return Not(permute_commutative(formula.body, variant, depth + 1))
    if isinstance(formula, (And, Or)):
        parts = [permute_commutative(part, variant, depth + 1) for part in formula.parts]
        if len(parts) > 1:
            if variant % 2:
                parts.reverse()
            else:
                shift = ((variant // 2) + depth) % len(parts) or 1
                parts = parts[shift:] + parts[:shift]
        constructor = And if isinstance(formula, And) else Or
        return constructor(tuple(parts))
    if isinstance(formula, Implies):
        return Implies(
            permute_commutative(formula.left, variant, depth + 1),
            permute_commutative(formula.right, variant, depth + 1),
        )
    if isinstance(formula, Exists):
        return Exists(formula.variable, permute_commutative(formula.body, variant, depth + 1))
    if isinstance(formula, ForAll):
        return ForAll(formula.variable, permute_commutative(formula.body, variant, depth + 1))
    raise TypeError(formula)


