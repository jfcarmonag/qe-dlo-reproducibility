"""Structural families and leakage-resistant partitions for DLO v2.

The module deliberately separates three notions that should not be conflated:

* a structural template ignores variable names and commutative child order;
* a generator family preserves the parameterized generation trace;
* a composition records only the ordered sequence of QE mechanisms.

These levels support IID, held-out-family, and held-out-composition evaluation.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from typing import Iterable, Mapping, Sequence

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
    free_variables,
    parse_formula,
)


WRAPPER_KINDS = (
    "E.interval",
    "E.equality",
    "A.interval",
    "A.equality",
    "E.branch",
    "A.conj_branch",
)


def _digest(namespace: str, value: str, length: int = 16) -> str:
    payload = f"dlo-v2:{namespace}:{value}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:length]


def _trace(record_or_trace: Mapping | Sequence[str]) -> tuple[str, ...]:
    if isinstance(record_or_trace, Mapping):
        trace = record_or_trace.get("generator", {}).get("trace", ())
    else:
        trace = record_or_trace
    if isinstance(trace, str):
        trace = trace.split(" > ")
    return tuple(str(step) for step in trace)


def wrapper_kind(step: str) -> str | None:
    """Map a concrete generator trace step to its mathematical QE mechanism."""

    if step.startswith("E_interval_"):
        return "E.interval"
    if step.startswith("E_eq_"):
        return "E.equality"
    if step.startswith("A_interval_"):
        return "A.interval"
    if step.startswith("A_eq_"):
        return "A.equality"
    if step.startswith("E_branch_"):
        return "E.branch"
    if step.startswith("A_conj_"):
        return "A.conj_branch"
    if step.startswith("base_qf_"):
        return None
    raise ValueError(f"Unknown DLO generator trace step: {step!r}")


def family_template(record_or_trace: Mapping | Sequence[str]) -> str:
    """Return a parameterized trace, retaining mechanisms but hiding counts."""

    trace = _trace(record_or_trace)
    if not trace:
        raise ValueError("A generator trace is required")
    return " > ".join(re.sub(r"\d+", "N", step) for step in trace)


def family_id(record_or_trace: Mapping | Sequence[str]) -> str:
    return f"fam-{_digest('family', family_template(record_or_trace))}"


def composition_template(record_or_trace: Mapping | Sequence[str]) -> str:
    kinds = tuple(filter(None, (wrapper_kind(step) for step in _trace(record_or_trace))))
    if not kinds:
        raise ValueError("A quantified composition requires at least one wrapper")
    return " > ".join(kinds)


def composition_id(record_or_trace: Mapping | Sequence[str]) -> str:
    return f"comp-{_digest('composition', composition_template(record_or_trace))}"


def _term_key(variable: Var, free_mapping: Mapping[str, str], bound: tuple[str, ...]) -> str:
    for distance, name in enumerate(reversed(bound)):
        if variable.name == name:
            return f"B{distance}"
    try:
        return free_mapping[variable.name]
    except KeyError as error:
        raise ValueError(f"Unclassified variable {variable.name!r}") from error


def _shape(formula: Formula, free_mapping: Mapping[str, str], bound: tuple[str, ...]) -> tuple:
    if isinstance(formula, Bool):
        return ("bool", formula.value)
    if isinstance(formula, Less):
        return (
            "lt",
            _term_key(formula.left, free_mapping, bound),
            _term_key(formula.right, free_mapping, bound),
        )
    if isinstance(formula, Equal):
        terms = sorted(
            (
                _term_key(formula.left, free_mapping, bound),
                _term_key(formula.right, free_mapping, bound),
            )
        )
        return ("eq", *terms)
    if isinstance(formula, Not):
        return ("not", _shape(formula.body, free_mapping, bound))
    if isinstance(formula, (And, Or)):
        operator = "and" if isinstance(formula, And) else "or"
        parts = sorted(
            (_shape(part, free_mapping, bound) for part in formula.parts),
            key=repr,
        )
        return (operator, *parts)
    if isinstance(formula, Implies):
        return (
            "implies",
            _shape(formula.left, free_mapping, bound),
            _shape(formula.right, free_mapping, bound),
        )
    if isinstance(formula, (Exists, ForAll)):
        quantifier = "exists" if isinstance(formula, Exists) else "forall"
        return (quantifier, _shape(formula.body, free_mapping, bound + (formula.variable.name,)))
    raise TypeError(formula)


def structural_template(formula_or_text: Formula | str) -> str:
    """Canonical AST template invariant to variable names and commutative order.

    Free-variable canonization considers every bijection and takes the lexicographic
    minimum. DLO v2 formulas have at most a handful of free variables, so the exact
    procedure is cheap and avoids a name-dependent first-occurrence heuristic.
    Bound variables use de Bruijn distances and are therefore alpha-invariant.
    """

    formula = parse_formula(formula_or_text) if isinstance(formula_or_text, str) else formula_or_text
    names = sorted(variable.name for variable in free_variables(formula))
    labels = tuple(f"F{index}" for index in range(len(names)))
    candidates = []
    for permutation in itertools.permutations(labels):
        mapping = dict(zip(names, permutation))
        candidates.append(_shape(formula, mapping, ()))
    shape = min(candidates, key=repr) if candidates else _shape(formula, {}, ())
    return json.dumps(shape, ensure_ascii=True, separators=(",", ":"))


def structural_id(formula_or_text: Formula | str) -> str:
    return f"struct-{_digest('structure', structural_template(formula_or_text), length=24)}"
