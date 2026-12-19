"""Provisional cell/answer balancing and bounded reinforcement of sparse cells.

Keep the frozen grammar/library and all original answers. Only the requested
sampling policy changes: extend underrepresented (Q,A) cells, then select with
equal-cell budgets and answer-first round robin. Never create train/test splits.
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

from src.dlo_core import free_variables, render
from src.diverse_qe_probe import (
    WorkLimit, all_names, certify, occurrences, parse_surface, path_metrics, profile, replace_at, shape_id,
)
from src.diverse_qe_library import EquivalenceLibrary
from src.compose_diverse_qe_library import checked_payload, state_diagnostics

VERSION = "diverse-qe-balanced-development-0.1"
CELLS = tuple((q, a) for q in range(1, 5) for a in range(q))


def cell(row):
    return row["metrics"]["Q"], row["metrics"]["A"]


def rank(seed, *values):
    return hashlib.sha256(json.dumps([seed, *values], sort_keys=True).encode()).hexdigest()


def unique_rows(rows):
    seen, result = set(), []
    for row in rows:
        if row["structure_id"] not in seen:
            seen.add(row["structure_id"])
            result.append(row)
    return result


def reinforce(library, base, per_cell=256, attempts_per_cell=20000, seed=2026091609, progress=False):
    if not 1 <= per_cell <= 256 or not 1 <= attempts_per_cell <= 20000:
        raise ValueError("Local development bounds: <=256 per cell and <=20000 attempts per cell")
    if any(r["metrics"]["vacuous_binders"] for r in base):
        raise ValueError("Parent reservoir must be nonvacuous")
    added, proposals, controls, runs = [], [], [], []
    seen = {r["structure_id"] for r in base}
    match_cache, ast_cache = {}, {}
    for q, a in CELLS:
        reservoir = unique_rows(base + added)
        count = sum(cell(r) == (q, a) for r in reservoir)
        initial, start = count, len(proposals)
        # Parents are selected by formula properties, never by library mechanism.
        parents = [r for r in reservoir if r["Q"] == q - 1 and r["metrics"]["A"] in (a - 1, a)]
        grouped = defaultdict(lambda: defaultdict(list))
        for row in parents:
            grouped[row["target_semantic_key"]][row["root_id"]].append(row)
        rng = random.Random(int(rank(seed, q, a), 16))
        keys = sorted(grouped)
        rng.shuffle(keys)
        key_uses, root_uses, parent_uses = Counter(), Counter(), Counter()
        if progress and count < per_cell:
            print(f"Reinforcing Q={q}, A={a}: {count}/{per_cell}, {len(keys)} parent answer classes", flush=True)
        for attempt in range(attempts_per_cell if keys and count < per_cell else 0):
            key = keys[attempt % len(keys)]
            root_ids = sorted(grouped[key])
            root_id = min(root_ids, key=lambda r: (root_uses[r], rank(seed, q, a, r)))
            candidates = grouped[key][root_id]
            parent = min(candidates, key=lambda r: (parent_uses[r["id"]], rank(seed, q, a, r["id"])))
            key_uses[key] += 1
            root_uses[root_id] += 1
            parent_uses[parent["id"]] += 1
            if parent["id"] not in ast_cache:
                ast_cache[parent["id"]] = parse_surface(parent["input"])
            before = ast_cache[parent["id"]]
            path, local = rng.choice(list(occurrences(before)))
            proposal = {"id": len(proposals), "requested_cell": [q, a], "attempt": attempt,
                        "parent_state_id": parent["id"], "root_id": root_id,
                        "whole_before": render(before), "local_before": render(local), "path": path}
            try:
                if local not in match_cache:
                    match_cache[local] = library.matches(local)
                names, matches = match_cache[local]
                local_q = path_metrics(local)["Q"]
                compatible = [(identity, p) for identity, p in matches
                              if library.entries[identity]["metrics"]["Q"] == local_q + 1]
                proposal.update(matching_entries=len(matches), increment_one_entries=len(compatible))
                if not compatible:
                    status = "no_increment_one_match"
                else:
                    identity, permutation = rng.choice(compatible)
                    replacement = library.replacement(identity, permutation, names, all_names(before))
                    candidate = replace_at(before, path, replacement)
                    metrics = profile(candidate)
                    proposal.update(entry_id=identity, permutation=permutation, local_after=render(replacement),
                                    whole_after=render(candidate), resulting_cell=[metrics["Q"], metrics["A"]])
                    assert metrics["Q"] == q
                    assert free_variables(replacement) == free_variables(local)
                    if metrics["N"] > 80 or metrics["depth"] > 20:
                        status = "syntax_limit"
                    elif (metrics["Q"], metrics["A"]) != (q, a):
                        # Unretained syntactic proposal: no semantic validity claim.
                        status = "outside_requested_cell"
                    else:
                        status = certify(local, replacement)
                        if status == "different":
                            raise AssertionError("Local meaning changed")
                        target = parse_surface(parent["target"])
                        if status == "equivalent":
                            status = certify(target, candidate)
                            if status == "different":
                                raise AssertionError("Original answer changed")
                        if status == "equivalent":
                            identity = shape_id(candidate)
                            is_control = metrics["vacuous_binders"] > 0
                            if not is_control and identity in seen:
                                status = "duplicate_structure"
                            else:
                                rows = controls if is_control else added
                                row = {"id": f'{"reinforce-control" if is_control else "reinforce-state"}-{len(rows):05}',
                                       "root_id": root_id, "parent_state_id": parent["id"], "Q": q,
                                       "proposal_id": proposal["id"], "input": render(candidate),
                                       "target": parent["target"], "target_semantic_key": key,
                                       "structure_id": identity, "metrics": metrics,
                                       "diagnostics": state_diagnostics(candidate, target),
                                       "status": "vacuous_control" if is_control else "development_only",
                                       "verification": "local_and_original_target_order_types_and_z3"}
                                rows.append(row)
                                if is_control:
                                    status = "vacuous_control"
                                else:
                                    seen.add(identity)
                                    count += 1
                                    status = "accepted"
            except WorkLimit as error:
                status = "exact_evaluation_limit"
                proposal["detail"] = str(error)
            proposal["status"] = status
            proposals.append(proposal)
            if progress and (attempt + 1) % 2000 == 0:
                print(f"Q={q}, A={a}: {count}/{per_cell} after {attempt+1} attempts", flush=True)
            if count >= per_cell:
                break
        runs.append({"cell": [q, a], "initial_unique": initial, "final_unique": count,
                     "attempts": len(proposals) - start, "parent_answer_classes": len(keys),
                     "status": "covered" if count >= per_cell else "shortfall",
                     "parent_answer_attempts": dict(sorted(key_uses.items()))})
    return added, proposals, controls, runs


def select_balanced(rows, per_cell=256, seed=2026091610):
    if not 1 <= per_cell <= 256:
        raise ValueError("Provisional per-cell size must be 1..256")
    rows = unique_rows(rows)
    selected, global_answers, global_roots = [], Counter(), Counter()
    for q, a in CELLS:
        grouped = defaultdict(list)
        for row in rows:
            if cell(row) == (q, a):
                grouped[row["target_semantic_key"]].append(row)
        answer_uses, profile_uses = Counter(), Counter()
        while grouped and sum(answer_uses.values()) < per_cell:
            key = min(grouped, key=lambda k: (answer_uses[k], global_answers[k], rank(seed, q, a, k)))
            def tie(row):
                m = row["metrics"]
                features = (m["F"], m["V"], m["R"], m["connectives"]["implies"] > 0,
                            m["bound_edges"] > 0, m["N"] // 10)
                return (global_roots[row["root_id"]], profile_uses[features], rank(seed, q, a, row["id"])), features
            row = min(grouped[key], key=lambda r: tie(r)[0])
            profile_uses[tie(row)[1]] += 1
            grouped[key].remove(row)
            if not grouped[key]:
                del grouped[key]
            selected.append(row)
            answer_uses[key] += 1
            global_answers[key] += 1
            global_roots[row["root_id"]] += 1
    return selected


def describe(rows):
    counts = Counter(r["target_semantic_key"] for r in rows)
    n = len(rows)
    return {"states": n, "unique_structures": len({r["structure_id"] for r in rows}),
            "roots": len({r["root_id"] for r in rows}), "answer_signatures": len(counts),
            "largest_answer_class": max(counts.values(), default=0),
            "effective_answer_classes": math.exp(-sum(v/n * math.log(v/n) for v in counts.values())) if n else 0,
            "constant_answers": sum(r["diagnostics"]["constant"] for r in rows),
            "vacuous": sum(r["metrics"]["vacuous_binders"] > 0 for r in rows),
            "copyable_answers": sum(r["diagnostics"]["copyable_qf_subformula"] for r in rows),
            "all_quantified_blocks_constant": sum(r["diagnostics"]["all_quantified_blocks_constant"] for r in rows),
            "block_diagnostics_unresolved": sum(r["diagnostics"]["block_diagnostics_unresolved"] > 0 for r in rows),
            "with_implication": sum(r["metrics"]["connectives"]["implies"] > 0 for r in rows),
            "with_bound_interaction": sum(r["metrics"]["bound_edges"] > 0 for r in rows),
            "free_variables": dict(sorted(Counter(r["metrics"]["F"] for r in rows).items())),
            "connective_variety": dict(sorted(Counter(r["metrics"]["V"] for r in rows).items()))}
