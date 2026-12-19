"""Dependency-free AST and exact quantifier elimination for DLO.

The implementation follows the standard DLO procedure: convert to negation normal
form, expand to DNF, and project one existential variable from each conjunction.
Universal quantifiers are handled by duality.  The output language is ``<`` and ``=``
with Boolean connectives and no quantifiers.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterable
import re


class Formula:
    """Base class for the canonical DLO AST."""


@dataclass(frozen=True, order=True)
class Var:
    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Bool(Formula):
    value: bool


TRUE = Bool(True)
FALSE = Bool(False)


@dataclass(frozen=True)
class Less(Formula):
    left: Var
    right: Var


@dataclass(frozen=True)
class Equal(Formula):
    left: Var
    right: Var

    def __post_init__(self) -> None:
        if self.right < self.left:
            left, right = self.left, self.right
            object.__setattr__(self, "left", right)
            object.__setattr__(self, "right", left)


@dataclass(frozen=True)
class Not(Formula):
    body: Formula


@dataclass(frozen=True)
class And(Formula):
    parts: tuple[Formula, ...]


@dataclass(frozen=True)
class Or(Formula):
    parts: tuple[Formula, ...]


@dataclass(frozen=True)
class Implies(Formula):
    left: Formula
    right: Formula


@dataclass(frozen=True)
class Exists(Formula):
    variable: Var
    body: Formula


@dataclass(frozen=True)
class ForAll(Formula):
    variable: Var
    body: Formula


class ParseError(ValueError):
    pass


TOKEN_RE = re.compile(r"\s*(->|[()&|~<=>.]|[A-Za-z_][A-Za-z_0-9]*)")


def tokenize(text: str) -> list[str]:
    replacements = {
        "∀": "A ",
        "∃": "E ",
        "¬": "~",
        "∧": "&",
        "∨": "|",
        "→": "->",
    }
    text = str(text)
    for source, target in replacements.items():
        text = text.replace(source, target)
    tokens: list[str] = []
    position = 0
    while position < len(text):
        match = TOKEN_RE.match(text, position)
        if not match:
            raise ParseError(f"Unexpected token at position {position}: {text[position:position+30]!r}")
        tokens.append(match.group(1))
        position = match.end()
    return tokens


class Parser:
    def __init__(self, tokens: list[str]):
        self.tokens = tokens
        self.position = 0

    def peek(self) -> str | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def take(self, expected: str | None = None) -> str:
        token = self.peek()
        if token is None:
            raise ParseError("Unexpected end of input")
        if expected is not None and token != expected:
            raise ParseError(f"Expected {expected!r}, got {token!r} at token {self.position}")
        self.position += 1
        return token

    def parse(self) -> Formula:
        formula = self.parse_implication()
        if self.peek() is not None:
            raise ParseError(f"Extra token {self.peek()!r} at token {self.position}")
        return formula

    def parse_implication(self) -> Formula:
        left = self.parse_or()
        if self.peek() == "->":
            self.take("->")
            return Implies(left, self.parse_implication())
        return left

    def parse_or(self) -> Formula:
        parts = [self.parse_and()]
        while self.peek() == "|":
            self.take("|")
            parts.append(self.parse_and())
        return disjunction(parts)

    def parse_and(self) -> Formula:
        parts = [self.parse_unary()]
        while self.peek() == "&":
            self.take("&")
            parts.append(self.parse_unary())
        return conjunction(parts)

    def parse_unary(self) -> Formula:
        if self.peek() == "~":
            self.take("~")
            return Not(self.parse_unary())
        if self.peek() in ("E", "A"):
            quantifier = self.take()
            variable = Var(self.take_identifier())
            self.take(".")
            body = self.parse_unary()
            return Exists(variable, body) if quantifier == "E" else ForAll(variable, body)
        if self.peek() == "(":
            self.take("(")
            formula = self.parse_implication()
            self.take(")")
            return formula
        if self.peek() in ("True", "False"):
            return Bool(self.take() == "True")
        return self.parse_atom()

    def take_identifier(self) -> str:
        token = self.take()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", token):
            raise ParseError(f"Expected variable, got {token!r}")
        if token in ("A", "E", "True", "False"):
            raise ParseError(f"Reserved word {token!r} cannot be a variable")
        return token

    def parse_atom(self) -> Formula:
        left = Var(self.take_identifier())
        operator = self.take()
        if operator not in ("<", "="):
            raise ParseError(f"Expected '<' or '=', got {operator!r}")
        right = Var(self.take_identifier())
        return Less(left, right) if operator == "<" else Equal(left, right)


def parse_formula(text: str) -> Formula:
    return Parser(tokenize(text)).parse()


def less(left: str, right: str) -> Less:
    return Less(Var(left), Var(right))


def equal(left: str, right: str) -> Equal:
    return Equal(Var(left), Var(right))


def _key(formula: Formula) -> str:
    return render(formula)


def _complement(formula: Formula) -> Formula:
    return formula.body if isinstance(formula, Not) else Not(formula)


def conjunction(parts: Iterable[Formula]) -> Formula:
    flat: list[Formula] = []
    for part in parts:
        if part == FALSE:
            return FALSE
        if part == TRUE:
            continue
        flat.extend(part.parts if isinstance(part, And) else (part,))
    unique = set(flat)
    if any(_complement(part) in unique for part in unique):
        return FALSE
    ordered = tuple(sorted(unique, key=_key))
    if not ordered:
        return TRUE
    return ordered[0] if len(ordered) == 1 else And(ordered)


def disjunction(parts: Iterable[Formula]) -> Formula:
    flat: list[Formula] = []
    for part in parts:
        if part == TRUE:
            return TRUE
        if part == FALSE:
            continue
        flat.extend(part.parts if isinstance(part, Or) else (part,))
    unique = set(flat)
    if any(_complement(part) in unique for part in unique):
        return TRUE
    ordered = tuple(sorted(unique, key=_key))
    if not ordered:
        return FALSE
    return ordered[0] if len(ordered) == 1 else Or(ordered)


def render(formula: Formula) -> str:
    if isinstance(formula, Bool):
        return "True" if formula.value else "False"
    if isinstance(formula, Less):
        return f"({formula.left} < {formula.right})"
    if isinstance(formula, Equal):
        return f"({formula.left} = {formula.right})"
    if isinstance(formula, Not):
        return f"~{render(formula.body)}"
    if isinstance(formula, And):
        return "(" + " & ".join(render(part) for part in formula.parts) + ")"
    if isinstance(formula, Or):
        return "(" + " | ".join(render(part) for part in formula.parts) + ")"
    if isinstance(formula, Implies):
        return f"({render(formula.left)} -> {render(formula.right)})"
    if isinstance(formula, Exists):
        return f"E {formula.variable}. {render(formula.body)}"
    if isinstance(formula, ForAll):
        return f"A {formula.variable}. {render(formula.body)}"
    raise TypeError(f"Unknown formula: {formula!r}")


def free_variables(formula: Formula) -> frozenset[Var]:
    if isinstance(formula, Bool):
        return frozenset()
    if isinstance(formula, (Less, Equal)):
        return frozenset((formula.left, formula.right))
    if isinstance(formula, Not):
        return free_variables(formula.body)
    if isinstance(formula, (And, Or)):
        return frozenset().union(*(free_variables(part) for part in formula.parts))
    if isinstance(formula, Implies):
        return free_variables(formula.left) | free_variables(formula.right)
    if isinstance(formula, (Exists, ForAll)):
        return free_variables(formula.body) - {formula.variable}
    raise TypeError(formula)


def all_variables(formula: Formula) -> frozenset[Var]:
    """Return every variable occurring in a formula, including bound variables."""

    if isinstance(formula, Bool):
        return frozenset()
    if isinstance(formula, (Less, Equal)):
        return frozenset((formula.left, formula.right))
    if isinstance(formula, Not):
        return all_variables(formula.body)
    if isinstance(formula, (And, Or)):
        return frozenset().union(*(all_variables(part) for part in formula.parts))
    if isinstance(formula, Implies):
        return all_variables(formula.left) | all_variables(formula.right)
    if isinstance(formula, (Exists, ForAll)):
        return all_variables(formula.body) | {formula.variable}
    raise TypeError(formula)


def node_count(formula: Formula) -> int:
    if isinstance(formula, (Bool, Less, Equal)):
        return 1
    if isinstance(formula, Not):
        return 1 + node_count(formula.body)
    if isinstance(formula, (And, Or)):
        return 1 + sum(node_count(part) for part in formula.parts)
    if isinstance(formula, Implies):
        return 1 + node_count(formula.left) + node_count(formula.right)
    if isinstance(formula, (Exists, ForAll)):
        return 1 + node_count(formula.body)
    raise TypeError(formula)


def formula_depth(formula: Formula) -> int:
    if isinstance(formula, (Bool, Less, Equal)):
        return 1
    if isinstance(formula, Not):
        return 1 + formula_depth(formula.body)
    if isinstance(formula, (And, Or)):
        return 1 + max((formula_depth(part) for part in formula.parts), default=0)
    if isinstance(formula, Implies):
        return 1 + max(formula_depth(formula.left), formula_depth(formula.right))
    if isinstance(formula, (Exists, ForAll)):
        return 1 + formula_depth(formula.body)
    raise TypeError(formula)


def quantifier_signature(formula: Formula) -> str:
    if isinstance(formula, (Bool, Less, Equal)):
        return ""
    if isinstance(formula, Not):
        return quantifier_signature(formula.body)
    if isinstance(formula, (And, Or)):
        return "".join(quantifier_signature(part) for part in formula.parts)
    if isinstance(formula, Implies):
        return quantifier_signature(formula.left) + quantifier_signature(formula.right)
    if isinstance(formula, Exists):
        return "E" + quantifier_signature(formula.body)
    if isinstance(formula, ForAll):
        return "A" + quantifier_signature(formula.body)
    raise TypeError(formula)


def quantifier_count(formula: Formula) -> int:
    return len(quantifier_signature(formula))


def quantifier_alternations(formula: Formula) -> int:
    signature = quantifier_signature(formula)
    return sum(left != right for left, right in zip(signature, signature[1:]))


def substitute(formula: Formula, variable: Var, replacement: Var) -> Formula:
    """Capture-safe substitution used after finding ``variable = replacement``."""

    def term(value: Var) -> Var:
        return replacement if value == variable else value

    if isinstance(formula, Bool):
        return formula
    if isinstance(formula, Less):
        return simplify_literal(Less(term(formula.left), term(formula.right)))
    if isinstance(formula, Equal):
        return simplify_literal(Equal(term(formula.left), term(formula.right)))
    if isinstance(formula, Not):
        body = substitute(formula.body, variable, replacement)
        return simplify_literal(Not(body))
    if isinstance(formula, And):
        return conjunction(substitute(part, variable, replacement) for part in formula.parts)
    if isinstance(formula, Or):
        return disjunction(substitute(part, variable, replacement) for part in formula.parts)
    if isinstance(formula, Implies):
        return Implies(
            substitute(formula.left, variable, replacement),
            substitute(formula.right, variable, replacement),
        )
    if isinstance(formula, (Exists, ForAll)):
        if formula.variable == variable:
            return formula
        return type(formula)(formula.variable, substitute(formula.body, variable, replacement))
    raise TypeError(formula)


def simplify_literal(formula: Formula) -> Formula:
    if isinstance(formula, Bool):
        return formula
    if isinstance(formula, Less) and formula.left == formula.right:
        return FALSE
    if isinstance(formula, Equal) and formula.left == formula.right:
        return TRUE
    if isinstance(formula, Not):
        if formula.body == TRUE:
            return FALSE
        if formula.body == FALSE:
            return TRUE
        if isinstance(formula.body, Less) and formula.body.left == formula.body.right:
            return TRUE
        if isinstance(formula.body, Equal) and formula.body.left == formula.body.right:
            return FALSE
    return formula


def to_nnf(formula: Formula, negated: bool = False) -> Formula:
    """Return negation normal form, also expanding non-strict order literals."""

    if isinstance(formula, Bool):
        return Bool(formula.value != negated)
    if isinstance(formula, (Less, Equal)):
        return simplify_literal(Not(formula) if negated else formula)
    if isinstance(formula, Not):
        return to_nnf(formula.body, not negated)
    if isinstance(formula, Implies):
        return to_nnf(disjunction((Not(formula.left), formula.right)), negated)
    if isinstance(formula, And):
        constructor = disjunction if negated else conjunction
        return constructor(to_nnf(part, negated) for part in formula.parts)
    if isinstance(formula, Or):
        constructor = conjunction if negated else disjunction
        return constructor(to_nnf(part, negated) for part in formula.parts)
    if isinstance(formula, Exists):
        quantifier = ForAll if negated else Exists
        return quantifier(formula.variable, to_nnf(formula.body, negated))
    if isinstance(formula, ForAll):
        quantifier = Exists if negated else ForAll
        return quantifier(formula.variable, to_nnf(formula.body, negated))
    raise TypeError(formula)


def _expand_negated_less(formula: Formula) -> Formula:
    """Replace ``not (a < b)`` by ``b < a or b = a`` before DNF projection."""

    if isinstance(formula, Not) and isinstance(formula.body, Less):
        atom = formula.body
        return disjunction((Less(atom.right, atom.left), Equal(atom.right, atom.left)))
    if isinstance(formula, And):
        return conjunction(_expand_negated_less(part) for part in formula.parts)
    if isinstance(formula, Or):
        return disjunction(_expand_negated_less(part) for part in formula.parts)
    return formula


def to_dnf(formula: Formula) -> Formula:
    """Convert a quantifier-free NNF formula into deterministic DNF."""

    formula = _expand_negated_less(formula)
    if isinstance(formula, (Bool, Less, Equal, Not)):
        return simplify_literal(formula)
    if isinstance(formula, Or):
        return disjunction(to_dnf(part) for part in formula.parts)
    if isinstance(formula, And):
        choices: list[tuple[Formula, ...]] = []
        for part in formula.parts:
            dnf_part = to_dnf(part)
            choices.append(dnf_part.parts if isinstance(dnf_part, Or) else (dnf_part,))
        return disjunction(conjunction(branch) for branch in product(*choices))
    raise ValueError("to_dnf expects a quantifier-free NNF formula")


def _parts(formula: Formula) -> tuple[Formula, ...]:
    return formula.parts if isinstance(formula, And) else (formula,)


def _equality_replacement(literal: Formula, variable: Var) -> Var | None:
    if not isinstance(literal, Equal):
        return None
    if literal.left == variable and literal.right != variable:
        return literal.right
    if literal.right == variable and literal.left != variable:
        return literal.left
    return None


def eliminate_exists_conjunction(variable: Var, body: Formula) -> Formula:
    """Project one variable from a conjunction of DLO literals."""

    if body in (TRUE, FALSE):
        return body
    literals = _parts(body)
    replacement = next(
        (term for literal in literals if (term := _equality_replacement(literal, variable))),
        None,
    )
    if replacement is not None:
        return conjunction(substitute(literal, variable, replacement) for literal in literals)

    lowers: list[Var] = []
    uppers: list[Var] = []
    independent: list[Formula] = []
    for literal in literals:
        literal = simplify_literal(literal)
        if literal == FALSE:
            return FALSE
        if literal == TRUE:
            continue
        if isinstance(literal, Less):
            if literal.left == variable:
                uppers.append(literal.right)
            elif literal.right == variable:
                lowers.append(literal.left)
            else:
                independent.append(literal)
        elif isinstance(literal, Not) and isinstance(literal.body, Equal):
            atom = literal.body
            if variable not in (atom.left, atom.right):
                independent.append(literal)
            # Removing finitely many points never empties a nonempty open interval/ray.
        elif isinstance(literal, Equal):
            independent.append(literal)
        else:
            raise ValueError(f"projection expected a literal, got {literal!r}")

    projected = [Less(lower, upper) for lower, upper in product(lowers, uppers)]
    return conjunction((*independent, *projected))


def _eliminate_nnf(formula: Formula) -> Formula:
    if isinstance(formula, (Bool, Less, Equal, Not)):
        return simplify_literal(formula)
    if isinstance(formula, And):
        return conjunction(_eliminate_nnf(part) for part in formula.parts)
    if isinstance(formula, Or):
        return disjunction(_eliminate_nnf(part) for part in formula.parts)
    if isinstance(formula, Exists):
        body = to_dnf(_eliminate_nnf(formula.body))
        branches = body.parts if isinstance(body, Or) else (body,)
        return disjunction(eliminate_exists_conjunction(formula.variable, branch) for branch in branches)
    if isinstance(formula, ForAll):
        return to_nnf(_eliminate_nnf(Exists(formula.variable, to_nnf(formula.body, True))), True)
    raise TypeError(formula)


def eliminate(formula: Formula) -> Formula:
    """Return an exactly equivalent quantifier-free DLO formula."""

    result = _eliminate_nnf(to_nnf(formula))
    return to_dnf(to_nnf(result))


def evaluate_qf(formula: Formula, assignment: dict[str, int]) -> bool:
    """Evaluate a quantifier-free formula; useful for differential tests."""

    if isinstance(formula, Bool):
        return formula.value
    if isinstance(formula, Less):
        return assignment[formula.left.name] < assignment[formula.right.name]
    if isinstance(formula, Equal):
        return assignment[formula.left.name] == assignment[formula.right.name]
    if isinstance(formula, Not):
        return not evaluate_qf(formula.body, assignment)
    if isinstance(formula, And):
        return all(evaluate_qf(part, assignment) for part in formula.parts)
    if isinstance(formula, Or):
        return any(evaluate_qf(part, assignment) for part in formula.parts)
    if isinstance(formula, Implies):
        return not evaluate_qf(formula.left, assignment) or evaluate_qf(formula.right, assignment)
    raise ValueError("evaluate_qf requires a quantifier-free formula")


def interval_example(lower: str, upper: str, bound: str = "z1") -> tuple[Formula, Formula]:
    z = Var(bound)
    quantified = Exists(z, conjunction((Less(Var(lower), z), Less(z, Var(upper)))))
    return quantified, eliminate(quantified)
