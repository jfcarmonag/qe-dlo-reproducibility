"""Step 4: same bounded walks, with syntactically vacuous proposals as controls.

The step-3 implementation is frozen for historical replay. This separate runner
changes only the disposition of certified candidates with unused binders. It does
not filter constant targets, copyable answers, or semantically redundant binders.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

from src.dlo_core import free_variables, render
from src.diverse_qe_probe import (
    WorkLimit, all_names, certify, occurrences, parse_surface, path_metrics,
    profile, replace_at, shape_id,
)
from src.diverse_qe_library import EquivalenceLibrary
from src.compose_diverse_qe_library import checked_payload, state_diagnostics

VERSION = "diverse-qe-nonvacuous-composition-0.1"


def run_composition(library, roots, seed=2026091604, walks=2, q_max=4, attempts_per_level=12):
    if not 1 <= walks <= 2 or not 1 <= q_max <= 4 or not 1 <= attempts_per_level <= 12:
        raise ValueError("Local probe bounds: two walks, four levels, twelve attempts")
    states, proposals, chains, controls = [], [], [], []
    match_cache = {}
    for root in roots:
        target = parse_surface(root["target"])
        if path_metrics(target)["Q"]:
            raise ValueError("Original target must be quantifier-free")
        for walk in range(walks):
            chain_id = f'{root["id"]}:walk{walk}'
            rng = random.Random(int(hashlib.sha256(f'{seed}:{chain_id}'.encode()).hexdigest(), 16))
            current, parent_id, reached = target, None, 0
            for wanted_q in range(1, q_max + 1):
                accepted = False
                for attempt in range(attempts_per_level):
                    path, local = rng.choice(list(occurrences(current)))
                    proposal = {"id": len(proposals), "chain_id": chain_id, "root_id": root["root_id"],
                                "wanted_Q": wanted_q, "attempt": attempt, "path": path,
                                "parent_state_id": parent_id, "whole_before": render(current),
                                "local_before": render(local)}
                    try:
                        if local not in match_cache:
                            match_cache[local] = library.matches(local)
                        names, matches = match_cache[local]
                        local_q = path_metrics(local)["Q"]
                        compatible = [(identity, p) for identity, p in matches
                                      if library.entries[identity]["metrics"]["Q"] == local_q + 1]
                        proposal["matching_entries"] = len(matches)
                        proposal["increment_one_entries"] = len(compatible)
                        if not compatible:
                            status = "no_increment_one_match"
                        else:
                            identity, permutation = rng.choice(compatible)
                            replacement = library.replacement(identity, permutation, names, all_names(current))
                            candidate = replace_at(current, path, replacement)
                            metrics = profile(candidate)
                            proposal.update(entry_id=identity, permutation=permutation,
                                            local_after=render(replacement), whole_after=render(candidate))
                            assert metrics["Q"] == wanted_q
                            assert free_variables(replacement) == free_variables(local)
                            if metrics["N"] > 80 or metrics["depth"] > 20:
                                status = "syntax_limit"
                            else:
                                status = certify(local, replacement)
                                if status == "different":
                                    raise AssertionError("Library lookup changed local meaning")
                                if status == "equivalent":
                                    status = certify(target, candidate)
                                    if status == "different":
                                        raise AssertionError("Composition changed original answer")
                                    if status == "equivalent":
                                        is_control = metrics["vacuous_binders"] > 0
                                        rows = controls if is_control else states
                                        identity = f'{"control" if is_control else "state"}-{len(rows):04}'
                                        state = {"id": identity, "chain_id": chain_id,
                                                 "root_id": root["root_id"], "parent_state_id": parent_id,
                                                 "walk": walk, "Q": wanted_q, "proposal_id": proposal["id"],
                                                 "input": render(candidate), "target": root["target"],
                                                 "target_semantic_key": root["target_semantic_key"],
                                                 "structure_id": shape_id(candidate), "metrics": metrics,
                                                 "diagnostics": state_diagnostics(candidate, target),
                                                 "verification": "local_and_original_target_order_types_and_z3",
                                                 "status": "vacuous_control" if is_control else "development_only"}
                                        rows.append(state)
                                        if is_control:
                                            # Controls never advance the main walk or reset its attempt budget.
                                            status = "vacuous_control"
                                        else:
                                            current, parent_id = candidate, state["id"]
                                            reached, accepted, status = wanted_q, True, "accepted"
                    except WorkLimit as error:
                        status = "exact_evaluation_limit"
                        proposal["detail"] = str(error)
                    proposal["status"] = status
                    proposals.append(proposal)
                    if accepted:
                        break
                if not accepted:
                    break
            chains.append({"id": chain_id, "root_id": root["root_id"], "target": root["target"],
                           "reached_Q": reached, "last_state_id": parent_id,
                           "status": "complete" if reached == q_max else "stopped_at_attempt_limit"})
    return states, proposals, chains, controls
