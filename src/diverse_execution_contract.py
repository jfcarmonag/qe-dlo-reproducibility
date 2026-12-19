"""Local contracts for the diverse-QE experiment. No network or paid runner.

Keep historical prompts, scoring and ledgers unchanged. Dollar figures here are
cost bounds/proxies, not an invoice. A future runner must persist reservations
BEFORE dispatch and retain them on uncertain failures; these helpers do no I/O.
"""
from __future__ import annotations

from copy import deepcopy
from decimal import Decimal
import random

from src.dlo_core import free_variables, quantifier_count
from src.diverse_qe_probe import WorkLimit, parse_surface, signature
from src.generate_dlo_interacting import z3_verify

VERSION = "diverse-qe-execution-contract-v1"
INSTRUCTION = (
    "Eliminate all quantifiers from the input formula in the theory of dense "
    "linear orders without endpoints (DLO), with only < and = as relations. "
    "E means exists and A means for all. Return exactly one equivalent "
    "quantifier-free formula, using only free variables of the input, <, =, "
    "~, &, |, ->, parentheses, and the constants True and False. "
    "Return only the formula: no explanation, proof, code fence, or label."
)
def prompt(formula):
    return INSTRUCTION + "\n\nFormula: " + formula + "\nAnswer:"


def score(row, prediction, *, truncated=False):
    """Accept semantic equivalents, including implications and constants.

    Verification is against the already certified target. Unknown verification
    is explicitly unresolved, not a semantic error. Disagreement halts scoring.
    """
    result = {"parseable": False, "contract": False, "correct": False,
              "status": "truncated" if truncated else "invalid_format"}
    if truncated:
        return result
    try:
        candidate = parse_surface(prediction)
    except (ValueError, RecursionError):
        return result
    result["parseable"] = True
    source, target = parse_surface(row["input"]), parse_surface(row["target"])
    names = sorted(v.name for v in free_variables(source))
    if quantifier_count(candidate) or not {v.name for v in free_variables(candidate)} <= set(names):
        result["status"] = "invalid_contract"
        return result
    result["contract"] = True
    try:
        semantic = signature(candidate, names) == signature(target, names)
    except WorkLimit:
        return dict(result, correct=None, status="unresolved_order_types")
    z3_status = z3_verify(candidate, target, timeout_ms=2000)
    if z3_status == "unknown":
        return dict(result, correct=None, status="unresolved_z3")
    if z3_status not in ("equivalent", "different"):
        raise RuntimeError(f"Unexpected verifier status: {z3_status}")
    if semantic != (z3_status == "equivalent"):
        raise RuntimeError("Output verifiers disagree; retain raw output and stop")
    return dict(result, correct=semantic, status="correct" if semantic else "semantic_error")


def batches(rows, seed, epoch, batch_size=20):
    """Deterministic full passes, no drops, no oversampling; independent of rules."""
    if batch_size < 1 or epoch < 1:
        raise ValueError("Positive batch size and epoch required")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate training IDs")
    ordered = sorted(rows, key=lambda r: r["id"])
    random.Random(f"{seed}:{epoch}").shuffle(ordered)
    return [ordered[i:i + batch_size] for i in range(0, len(ordered), batch_size)]
