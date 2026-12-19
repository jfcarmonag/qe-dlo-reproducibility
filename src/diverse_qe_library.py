"""Step 2: bounded semantic-index library, with no model calls or historical edits.

Library anchors certify identities, not training targets. A retrieved identity is
used only after matching the fixed meaning of an existing local query; accepted
whole-formula substitutions retain the original step-1 target.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
from itertools import combinations, permutations
import json
from pathlib import Path
import random
import time

from src.dlo_core import (
    And, Bool, Equal, Exists, ForAll, Less, Not, Or, Var, free_variables, render,
)
from src.diverse_qe_probe import (
    WorkLimit, all_names, certify, children, fresh_variable, grammar_proposal,
    occurrences, order_types, parse_surface, path_metrics, profile, rebuild,
    replace_at, shape_id, signature,
)

VERSION = "diverse-qe-library-0.1"


def bits_key(n, bits):
    if len(bits) != len(order_types(n)):
        raise ValueError("Wrong semantic signature length")
    return f"{n}:" + "".join(str(int(value)) for value in bits)


def balanced_join(cls, terms):
    if not terms:
        return Bool(cls is And)
    if len(terms) == 1:
        return terms[0]
    half = len(terms) // 2
    return cls((balanced_join(cls, terms[:half]), balanced_join(cls, terms[half:])))


def signature_anchor(names, bits):
    """A QF certificate anchor from exact weak types, not a shortest answer."""
    names = tuple(names)
    types = order_types(len(names))
    if len(bits) != len(types):
        raise ValueError("Signature/arity mismatch")
    if all(bits):
        return Bool(True)
    if not any(bits):
        return Bool(False)
    complement = sum(bits) > len(bits) / 2
    clauses = []
    for row, value in zip(types, bits):
        if value == complement:
            continue
        literals = []
        for i, j in combinations(range(len(names)), 2):
            a, b = Var(names[i]), Var(names[j])
            literals.append(Equal(a, b) if row[i] == row[j] else
                            Less(a, b) if row[i] < row[j] else Less(b, a))
        clauses.append(balanced_join(And, literals))
    disjunction = balanced_join(Or, clauses)
    return Not(disjunction) if complement else disjunction


def instantiate(formula, mapping, reserved=()):
    """Simultaneous free substitution with fresh, scope-aware bound renaming."""
    if {v.name for v in free_variables(formula)} != set(mapping):
        raise ValueError("Mapping must cover exactly the free parameters")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("This lookup requires a bijection, not variable merging")
    used = set(reserved) | set(mapping.values())

    def go(node, scope):
        if isinstance(node, (Less, Equal)):
            def term(v):
                return Var(scope[v.name] if v.name in scope else mapping[v.name])
            return type(node)(term(node.left), term(node.right))
        if isinstance(node, (Exists, ForAll)):
            fresh = fresh_variable(used)
            used.add(fresh.name)
            return type(node)(fresh, go(node.body, dict(scope, **{node.variable.name: fresh.name})))
        return rebuild(node, [go(part, scope) for part in children(node)])

    return go(formula, {})


def canonical_parameters(formula):
    names = sorted(v.name for v in free_variables(formula))
    return instantiate(formula, {name: f"p{i+1}" for i, name in enumerate(names)})


@lru_cache(maxsize=5)
def permuted_type_indices(n):
    types = order_types(n)
    indices = {row: i for i, row in enumerate(types)}
    return tuple((p, tuple(indices[tuple(row[i] for i in p)] for row in types))
                 for p in permutations(range(n)))


def orientation_keys(n, bits):
    """Keep a witness permutation; a permutation-invariant hash alone is unsafe."""
    seen = set()
    for perm, positions in permuted_type_indices(n):
        key = bits_key(n, tuple(bits[i] for i in positions))
        if key not in seen:
            seen.add(key)
            yield key, perm


def diagnostics(formula, names, bits):
    copyable = False
    for _, part in occurrences(formula):
        if path_metrics(part)["Q"] == 0 and {v.name for v in free_variables(part)} <= set(names):
            if signature(part, names) == tuple(bits):
                copyable = True
                break
    flip_effects = []
    for path, part in occurrences(formula):
        if isinstance(part, (Exists, ForAll)):
            flipped = (ForAll if isinstance(part, Exists) else Exists)(part.variable, part.body)
            try:
                flip_effects.append(signature(replace_at(formula, path, flipped), names) != tuple(bits))
            except WorkLimit:
                flip_effects.append(None)
    metrics = profile(formula)
    nonconstant = len(set(bits)) > 1
    basic = nonconstant and metrics["vacuous_binders"] == 0 and not copyable
    return {"constant": not nonconstant, "copyable_qf_subformula": copyable,
            "vacuous_binders": metrics["vacuous_binders"],
            "quantifier_flip_changes_meaning": flip_effects,
            "nonconstant_nonvacuous_not_copyable": basic,
            "also_every_quantifier_flip_changes_meaning": basic and all(x is True for x in flip_effects)}


def entry_from_formula(formula, proposal_index):
    formula = canonical_parameters(formula)
    names = sorted(v.name for v in free_variables(formula))
    if len(names) > 4:
        raise WorkLimit("At most four free parameters")
    bits = signature(formula, names)
    anchor = signature_anchor(names, bits)
    status = certify(formula, anchor)
    if status == "different":
        raise AssertionError("Signature anchor is not equivalent")
    if status != "equivalent":
        return None, "verifier_unknown"
    return {"id": shape_id(formula), "proposal_index": proposal_index,
            "formula": render(formula), "anchor": render(anchor), "parameters": names,
            "signature": list(bits), "metrics": profile(formula),
            "diagnostics": diagnostics(formula, names, bits),
            "verification": "exact_order_types_and_z3"}, "accepted"


def build_library(seed=2026091602, proposals=4096):
    rng = random.Random(seed)
    entries, log, stats, seen = [], [], Counter(), set()
    for i in range(proposals):
        pool_size = rng.choice((1, 2, 3, 4))
        variables = tuple(Var(f"p{j+1}") for j in range(pool_size))
        formula = grammar_proposal(rng, variables, set(), depth=4, max_quantifiers=2)
        row = {"proposal_index": i, "variable_pool": pool_size, "formula": render(formula)}
        metrics = profile(formula)
        if metrics["Q"] == 0:
            status = "no_quantifier"
        elif metrics["N"] > 80:
            status = "syntax_limit"
        else:
            identity = shape_id(formula)
            if identity in seen:
                status = "duplicate_structure"
            else:
                seen.add(identity)
                try:
                    entry, status = entry_from_formula(formula, i)
                    if entry is not None:
                        entries.append(entry)
                        row["entry_id"] = entry["id"]
                except WorkLimit as error:
                    status = "exact_evaluation_limit"
                    row["detail"] = str(error)
        stats[status] += 1
        row["status"] = status
        log.append(row)
    return entries, log, {"seed": seed, "proposals": proposals, "counts": dict(sorted(stats.items())),
                           "sampling": "step1 grammar, depth4, max2 quantifiers, uniform choice of variable-pool size1..4",
                           "constant_or_vacuous_filter": False}


class EquivalenceLibrary:
    def __init__(self, entries):
        self.entries = {row["id"]: row for row in entries}
        if len(self.entries) != len(entries):
            raise ValueError("Duplicate entry id")
        self.index = defaultdict(list)
        for row in entries:
            for key, permutation in orientation_keys(len(row["parameters"]), row["signature"]):
                self.index[key].append((row["id"], permutation))

    def matches(self, query):
        names = sorted(v.name for v in free_variables(query))
        key = bits_key(len(names), signature(query, names))
        return names, list(self.index.get(key, ()))

    def replacement(self, entry_id, permutation, names, reserved):
        row = self.entries[entry_id]
        mapping = {name: names[permutation[i]] for i, name in enumerate(row["parameters"])}
        return instantiate(parse_surface(row["formula"]), mapping, reserved)


def library_summary(entries, construction):
    signature_groups = defaultdict(list)
    for e in entries:
        # Quotient by free-variable permutation for descriptive diversity only.
        key = min(k for k, _ in orientation_keys(len(e["parameters"]), e["signature"]))
        signature_groups[key].append(e)
    classes = []
    for key, group in sorted(signature_groups.items()):
        shapes = {e["id"] for e in group}
        profiles = {tuple(e["metrics"][m] for m in ("Q", "A", "R", "C", "V", "R_implies", "bound_edges")) for e in group}
        classes.append({"semantic_key_modulo_permutation": key, "entries": len(group),
                        "unique_structures": len(shapes), "complexity_profiles": len(profiles),
                        "constant": group[0]["diagnostics"]["constant"],
                        "nonvacuous_not_copyable": sum(e["diagnostics"]["nonconstant_nonvacuous_not_copyable"] for e in group),
                        "flip_sensitive_too": sum(e["diagnostics"]["also_every_quantifier_flip_changes_meaning"] for e in group)})
    totals = {"entries": len(entries), "semantic_classes_by_arity_and_permutation": len(classes),
              "nonconstant_entries": sum(not e["diagnostics"]["constant"] for e in entries),
              "nonconstant_classes": sum(not c["constant"] for c in classes),
              "nonconstant_classes_with_multiple_profiles": sum(not c["constant"] and c["complexity_profiles"] > 1 for c in classes),
              "nonconstant_nonvacuous_not_copyable_entries": sum(e["diagnostics"]["nonconstant_nonvacuous_not_copyable"] for e in entries),
              "also_flip_sensitive_entries": sum(e["diagnostics"]["also_every_quantifier_flip_changes_meaning"] for e in entries),
              "entries_with_vacuity": sum(e["diagnostics"]["vacuous_binders"] > 0 for e in entries),
              "entries_with_copyable_answer": sum(e["diagnostics"]["copyable_qf_subformula"] for e in entries),
              "nonconstant_good_cells": dict(sorted(Counter(f'{e["metrics"]["Q"]},{e["metrics"]["A"]}' for e in entries if e["diagnostics"]["nonconstant_nonvacuous_not_copyable"]).items())),
              "arity_counts": dict(sorted(Counter(len(e["parameters"]) for e in entries).items()))}
    return {"construction": construction, "totals": totals, "semantic_classes": classes}
