from src.dlo_core import Formula
from src.verify_dlo_z3 import ast_to_z3

def z3_verify(left: Formula, right: Formula, timeout_ms: int = 2000) -> str:
    """Bound the entire QE + solver tactic; unknown is never accepted."""
    import z3
    try:
        outcome = z3.TryFor(z3.Then("simplify", "qe2", "smt"), timeout_ms)(
            z3.Xor(ast_to_z3(left, z3), ast_to_z3(right, z3)))
        result = outcome.as_expr()
        if z3.is_false(result):
            return "equivalent"
        if z3.is_true(result):
            return "different"
        return "unknown"
    except z3.Z3Exception:
        return "unknown"
