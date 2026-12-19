"""Syntax, construction and verification utilities."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import hashlib
from itertools import permutations, product
import json
import math
from pathlib import Path
import random
import time

from src.dlo_core import (
    And, Bool, Equal, Exists, ForAll, Formula, Implies, Less, Not, Or,
    Parser, Var, free_variables, render, tokenize,
)
from src.dlo_families import structural_id
from src.generate_dlo_interacting import z3_verify
from src.verify_dlo_finite_order_types import candidate_values

VERSION = "diverse-qe-feasibility-0.1"


class WorkLimit(RuntimeError):
    pass


class SurfaceParser(Parser):
    """Keep duplicate operands, grouping, order and Boolean tautologies intact."""

    def parse_and(self):
        left = self.parse_unary()
        while self.peek() == "&":
            self.take("&")
            left = And((left, self.parse_unary()))
        return left

    def parse_or(self):
        left = self.parse_and()
        while self.peek() == "|":
            self.take("|")
            left = Or((left, self.parse_and()))
        return left


def parse_surface(text):
    return SurfaceParser(tokenize(text)).parse()


def children(f):
    if isinstance(f, (And, Or)):
        return f.parts
    if isinstance(f, Implies):
        return (f.left, f.right)
    if isinstance(f, (Not, Exists, ForAll)):
        return (f.body,)
    return ()


def rebuild(f, parts):
    if isinstance(f, (And, Or)):
        return type(f)(tuple(parts))
    if isinstance(f, Implies):
        return Implies(*parts)
    if isinstance(f, Not):
        return Not(parts[0])
    if isinstance(f, (Exists, ForAll)):
        return type(f)(f.variable, parts[0])
    return f


def occurrences(f, path=()):
    yield path, f
    for i, child in enumerate(children(f)):
        yield from occurrences(child, path + (i,))


def replace_at(f, path, replacement):
    if not path:
        return replacement
    parts = list(children(f))
    parts[path[0]] = replace_at(parts[path[0]], path[1:], replacement)
    return rebuild(f, parts)


def nnf_surface(f, negative=False):
    """NNF without semantic simplification, flattening or prenex conversion."""
    if isinstance(f, Bool):
        return Bool(f.value != negative)
    if isinstance(f, (Less, Equal)):
        return Not(f) if negative else f
    if isinstance(f, Not):
        return nnf_surface(f.body, not negative)
    if isinstance(f, Implies):
        return nnf_surface(Or((Not(f.left), f.right)), negative)
    if isinstance(f, (And, Or)):
        cls = (Or if isinstance(f, And) else And) if negative else type(f)
        return cls(tuple(nnf_surface(p, negative) for p in f.parts))
    if isinstance(f, (Exists, ForAll)):
        cls = (ForAll if isinstance(f, Exists) else Exists) if negative else type(f)
        return cls(f.variable, nnf_surface(f.body, negative))
    raise TypeError(f)


def path_metrics(f):
    result = {"Q": 0, "R": 0, "A": 0, "B": 0, "R_implies": 0,
              "J": 0, "N": 0, "depth": 0}
    counts = Counter({"not": 0, "and": 0, "or": 0, "implies": 0})
    edges, vacuous = set(), []
    next_binder = 0

    def visit(node, prefix=(), env=None, boolean_depth=0, implications=0,
              boolean_sequence=(), depth=1):
        nonlocal next_binder
        env = {} if env is None else env
        result["N"] += 1
        result["depth"] = max(result["depth"], depth)
        if isinstance(node, (Exists, ForAll)):
            binder = next_binder
            next_binder += 1
            result["Q"] += 1
            prefix = prefix + (("E" if isinstance(node, Exists) else "A"),)
            env = dict(env, **{node.variable.name: binder})
            if node.variable not in free_variables(node.body):
                vacuous.append(binder)
        kind = {Not: "not", And: "and", Or: "or", Implies: "implies"}.get(type(node))
        if kind:
            # Generated and parsed trees are binary. Reject accidental n-ary use.
            if isinstance(node, (And, Or)) and len(node.parts) != 2:
                raise ValueError("Surface metrics require binary Boolean syntax")
            counts[kind] += 1
            boolean_depth += 1
            implications += int(kind == "implies")
            if kind in ("and", "or"):
                boolean_sequence = boolean_sequence + (kind,)
        if isinstance(node, (Less, Equal)):
            a, b = env.get(node.left.name), env.get(node.right.name)
            if a is not None and b is not None and a != b:
                edges.add(tuple(sorted((a, b))))
        result["R"] = max(result["R"], len(prefix))
        result["A"] = max(result["A"], sum(a != b for a, b in zip(prefix, prefix[1:])))
        result["B"] = max(result["B"], boolean_depth)
        result["R_implies"] = max(result["R_implies"], implications)
        result["J"] = max(result["J"], sum(a != b for a, b in zip(boolean_sequence, boolean_sequence[1:])))
        for p in children(node):
            visit(p, prefix, env, boolean_depth, implications, boolean_sequence, depth + 1)

    visit(f)
    result.update({"connectives": dict(counts), "C": sum(counts.values()),
                   "V": sum(v > 0 for v in counts.values()),
                   "D_implies": counts["implies"] / max(1, counts["and"] + counts["or"] + counts["implies"]),
                   "bound_edges": len(edges), "vacuous_binders": len(vacuous),
                   "I": len(edges) / math.comb(result["Q"], 2) if result["Q"] > 1 else 0})
    return result


def profile(f):
    raw = path_metrics(f)
    normalized = path_metrics(nnf_surface(f))
    return dict(raw, A_surface=raw["A"], A=normalized["A"], J=normalized["J"],
                N_nnf=normalized["N"], F=len(free_variables(f)), characters=len(render(f)))


def flatten_ac(f):
    parts = [flatten_ac(p) for p in children(f)]
    if isinstance(f, (And, Or)):
        flat = []
        for p in parts:
            flat.extend(p.parts if type(p) is type(f) else (p,))
        return type(f)(tuple(flat))
    return rebuild(f, parts)


def shape_id(f):
    return structural_id(flatten_ac(f))


@lru_cache(maxsize=5)
def order_types(n):
    if not 0 <= n <= 4:
        raise WorkLimit("Probe supports at most four locally free variables")
    if n == 0:
        return ((),)
    return tuple(v for v in product(range(n), repeat=n)
                 if set(v) == set(range(max(v) + 1)))


def signature(f, names=None, budget=250_000):
    names = tuple(sorted(v.name for v in free_variables(f))) if names is None else tuple(names)
    if not {v.name for v in free_variables(f)} <= set(names):
        raise ValueError("Missing free variable in signature")
    remaining = budget

    def evaluate(node, env):
        nonlocal remaining
        remaining -= 1
        if remaining < 0:
            raise WorkLimit("Exact order-type evaluation budget exceeded")
        if isinstance(node, Bool):
            return node.value
        if isinstance(node, Less):
            return env[node.left.name] < env[node.right.name]
        if isinstance(node, Equal):
            return env[node.left.name] == env[node.right.name]
        if isinstance(node, Not):
            return not evaluate(node.body, env)
        if isinstance(node, And):
            return all(evaluate(p, env) for p in node.parts)
        if isinstance(node, Or):
            return any(evaluate(p, env) for p in node.parts)
        if isinstance(node, Implies):
            return not evaluate(node.left, env) or evaluate(node.right, env)
        if isinstance(node, (Exists, ForAll)):
            values = (evaluate(node.body, dict(env, **{node.variable.name: value}))
                      for value in candidate_values(env))
            return any(values) if isinstance(node, Exists) else all(values)
        raise TypeError(node)

    bits = tuple(evaluate(f, dict(zip(names, map(Fraction, values))))
                 for values in order_types(len(names)))
    return bits


def semantic_key(f):
    names = tuple(sorted(v.name for v in free_variables(f)))
    types = order_types(len(names))
    table = dict(zip(types, signature(f, names)))
    choices = [tuple(table[tuple(v[i] for i in p)] for v in types)
               for p in permutations(range(len(names)))]
    canonical = min(choices)
    return f"arity{len(names)}:" + "".join(str(int(b)) for b in canonical)


def certify(left, right):
    names = sorted(v.name for v in free_variables(left) | free_variables(right))
    if signature(left, names) != signature(right, names):
        return "different"
    status = z3_verify(left, right, timeout_ms=2000)
    if status == "different":
        raise AssertionError("Independent semantic checks disagree")
    return status


def all_names(f):
    out = {v.name for v in free_variables(f)}
    for _, p in occurrences(f):
        if isinstance(p, (Exists, ForAll)):
            out.add(p.variable.name)
    return out


def rename_free(f, old, new):
    if new.name in all_names(f):
        raise ValueError("Replacement name must be fresh")

    def go(node):
        if isinstance(node, (Less, Equal)):
            return type(node)(new if node.left == old else node.left,
                              new if node.right == old else node.right)
        if isinstance(node, (Exists, ForAll)) and node.variable == old:
            return node
        return rebuild(node, [go(p) for p in children(node)])

    return go(f)


def fresh_variable(reserved):
    i = 1
    while f"z{i}" in reserved:
        i += 1
    return Var(f"z{i}")


def identity_proposal(f, rng, reserved):
    names = sorted(free_variables(f), key=lambda v: v.name)
    modes = ["equality_exists", "equality_forall"] if names else []
    if isinstance(f, Less):
        modes += ["density", "universal_order"]
    if not modes:
        return None, "no_applicable_identity"
    mode, z = rng.choice(modes), fresh_variable(reserved)
    if mode == "density":
        return Exists(z, And((Less(f.left, z), Less(z, f.right)))), mode
    if mode == "universal_order":
        return ForAll(z, Implies(Or((Less(z, f.left), Equal(z, f.left))), Less(z, f.right))), mode
    a = rng.choice(names)
    body = rename_free(f, a, z)
    if mode == "equality_exists":
        return Exists(z, And((Equal(z, a), body))), mode
    return ForAll(z, Implies(Equal(z, a), body)), mode


def grammar_proposal(rng, free, reserved, depth=4, max_quantifiers=2):
    """Unconditioned grammar proposals; no forced constraint path or truth label."""
    remaining = max_quantifiers
    used = set(reserved)

    def sample(level, available):
        nonlocal remaining
        if level <= 0 or rng.random() < .28:
            left, right = rng.choice(available), rng.choice(available)
            return rng.choice((Less, Equal))(left, right)
        choice = rng.random()
        if choice < .30 and remaining:
            z = fresh_variable(used)
            used.add(z.name)
            remaining -= 1
            return rng.choice((Exists, ForAll))(z, sample(level - 1, available + (z,)))
        if choice < .44:
            return Not(sample(level - 1, available))
        left, right = sample(level - 1, available), sample(level - 1, available)
        cls = rng.choice((And, Or, Implies))
        return cls(left, right) if cls is Implies else cls((left, right))

    if not free:
        return None
    return sample(depth, tuple(free))
