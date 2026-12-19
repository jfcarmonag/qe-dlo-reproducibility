"""Expand developmental QF roots; reuse the frozen, verified nonvacuous walks.

No new quality filters, grammar weights, library entries, final quotas or splits.
The scale cap is a local computing budget, not a benchmark design decision.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import time

from src.dlo_core import Var, free_variables, render
from src.diverse_qe_probe import grammar_proposal, parse_surface, profile, semantic_key, shape_id, signature
from src.diverse_qe_library import EquivalenceLibrary

VERSION = "diverse-qe-expanded-roots-0.1"
DEFAULT_SEEDS = (2026091605, 2026091606, 2026091607, 2026091608)


def generate_roots(previous_roots, seeds=DEFAULT_SEEDS, roots_per_batch=256):
    if not seeds or len(set(seeds)) != len(seeds) or len(seeds) > 4:
        raise ValueError("Use one to four distinct random seeds")
    if not 1 <= roots_per_batch <= 256:
        raise ValueError("Local expansion bound: 1 to 256 roots per batch")
    seen = {shape_id(parse_surface(row["target"])) for row in previous_roots}
    roots, draws = [], []
    for batch, seed in enumerate(seeds):
        rng, accepted = random.Random(seed), 0
        for attempt in range(roots_per_batch * 100):
            variables = tuple(Var(f"x{i+1}") for i in range(rng.choice((2, 3, 4))))
            formula = grammar_proposal(rng, variables, set(), depth=3, max_quantifiers=0)
            text = render(formula)
            draw = {"id": len(draws), "batch": batch, "seed": seed,
                    "attempt": attempt, "target": text, "variable_pool_size": len(variables)}
            if len(free_variables(formula)) < 2:
                draw["status"] = "insufficient_free_variables"
            else:
                identity = shape_id(formula)
                if identity in seen:
                    draw["status"] = "duplicate_structure"
                else:
                    seen.add(identity)
                    bits = signature(formula)
                    row = {"id": f"expanded-{batch}-{accepted:04}", "root_id": identity,
                           "batch": batch, "seed": seed, "draw_id": draw["id"], "target": text,
                           "target_semantic_key": semantic_key(formula), "target_signature": bits,
                           "target_constant": len(set(bits)) == 1,
                           "target_true_order_type_fraction": sum(bits) / len(bits),
                           "target_metrics": profile(formula), "status": "development_only"}
                    roots.append(row)
                    draw.update(status="accepted", root_id=identity, example_id=row["id"])
                    accepted += 1
            draws.append(draw)
            if accepted == roots_per_batch:
                break
        if accepted != roots_per_batch:
            raise RuntimeError("Root attempt cap reached; no silent quota change or partial export")
    return roots, draws
