from src.dlo_core import And, Or, Not, Implies, Exists, ForAll, Var, Less, Equal, Bool, render, all_variables
from src.diverse_qe_probe import parse_surface, certify
from src.metamorphic import permute_commutative

def bound_rename(formula):
    occupied = {v.name for v in all_variables(formula)}
    count = 0
    def visit(node, env):
        nonlocal count
        if isinstance(node, Bool):
            return node
        if isinstance(node, (Less, Equal)):
            return type(node)(Var(env.get(node.left.name, node.left.name)), Var(env.get(node.right.name, node.right.name)))
        if isinstance(node, (Exists, ForAll)):
            while True:
                count += 1
                name = f"bound{count}"
                if name not in occupied:
                    break
            occupied.add(name)
            return type(node)(Var(name), visit(node.body, dict(env, **{node.variable.name: name})))
        if isinstance(node, (And, Or)):
            return type(node)(tuple(visit(p, env) for p in node.parts))
        if isinstance(node, Not):
            return Not(visit(node.body, env))
        if isinstance(node, Implies):
            return Implies(visit(node.left, env), visit(node.right, env))
        raise TypeError(node)
    return visit(formula, {})


def paired_views(row):
    source = parse_surface(row["input"])
    result = [dict(row, view="original", source_id=row["id"])]
    for name, formula in (("bound_rename", bound_rename(source)),
                          ("commute", permute_commutative(source))):
        if certify(source, formula) != "equivalent":
            raise RuntimeError("Paired rewrite changed meaning")
        text = render(formula)
        result.append(dict(row, id=row["id"] + "-" + name, source_id=row["id"],
                           view=name, input=text, surface_changed=text != render(source)))
    return result
