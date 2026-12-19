"""A second implementation of the grammar and the order-type check.

Only Python's standard library is needed. All evaluations range over exact
integer ranks. A gap of 2**q between two occupied ranks allows q successive
midpoint insertions. 'named' restricts quantifiers to free-variable values.
"""
from functools import lru_cache
from itertools import product, permutations
import re

NAME = r'[a-zA-Z_][a-zA-Z_0-9]*'
TOKEN = re.compile(NAME + r'|->|[^\s]')
PRECEDENCE = {'->': 1, '|': 2, '&': 3}

@lru_cache(maxsize=10000)
def parse(text):
    tokens = TOKEN.findall(text)[::-1]
    def take(expected=None):
        if not tokens or expected is not None and tokens[-1] != expected:
            raise ValueError(text)
        return tokens.pop()
    def variable():
        v = take()
        if not re.fullmatch(NAME, v) or v in ('True','False','E','A'):
            raise ValueError(text)
        return v
    def expression(minimum=1):
        if not tokens:
            raise ValueError(text)
        top = tokens[-1]
        if top in ('True','False'):
            tree = (take(),)
        elif top == '(':
            take()
            tree = expression()
            take(')')
        elif top == '~':
            tree = (take(),expression(4))
        elif top in ('E','A'):
            op, name = take(),variable()
            take('.')
            tree = (op, name, expression(4))
        else:
            name, op = variable(),take()
            if op not in ('<','='):
                raise ValueError(text)
            tree = (op, name, variable())
        while tokens and PRECEDENCE.get(tokens[-1],0) >= minimum:
            op = take()
            tree = (op,tree,expression(PRECEDENCE[op] + (op!='->')))
        return tree
    tree = expression()
    if tokens:
        raise ValueError(text)
    return tree

def walk(t):
    yield t
    for part in t[1:]:
        if isinstance(part,tuple):
            yield from walk(part)

def free(t):
    op = t[0]
    if op in ('<','='):
        return set(t[1:])
    if op in ('E','A'):
        return free(t[2]) - {t[1]}
    return set().union(*(free(child) for child in t[1:]))

def quantifiers(t):
    return sum(a[0] in ('A','E') for a in walk(t))

def substitute(t, x, env=frozenset()):
    if t[0] in ('<','='):
        return (t[0], *(x if v in env else v for v in t[1:]))
    if t[0] in ('E','A'):
        return substitute(t[2], x, env | {t[1]})
    return (t[0], *(substitute(c,x,env) for c in t[1:]))

def render(t):
    op = t[0]
    if op in ('<','='):
        return f'({t[1]} {op} {t[2]})'
    if op == '~':
        return '~' + render(t[1])
    if op in PRECEDENCE:
        return f'({render(t[1])} {op} {render(t[2])})'
    if op not in ('True','False'):
        raise ValueError(t)
    return op

@lru_cache(None)
def types(n):
    return tuple(row for row in product(range(n),repeat=n)
                 if set(row)==set(range(len(set(row)))))

def evaluate(t, env, named=None, gap=1):
    op = t[0]
    if op in ('<','='):
        a,b = env[t[1]],env[t[2]]
        return a < b if op=='<' else a == b
    if op in ('True','False'):
        return op=='True'
    if op in ('E','A'):
        if named is None:
            points = sorted(set(env.values()))
            candidates = ([points[0]-gap, points[-1]+gap] + points +
                          [(a+b)//2 for a,b in zip(points,points[1:])]) if points else [0]
        else:
            candidates = named
        return (any if op=='E' else all)(
            evaluate(t[2],dict(env,**{t[1]:value}),named,gap) for value in candidates)
    left = evaluate(t[1],env,named,gap)
    if op=='~': return not left
    if op=='&': return left and evaluate(t[2],env,named,gap)
    if op=='|': return left or evaluate(t[2],env,named,gap)
    if op=='->': return (not left) or evaluate(t[2],env,named,gap)
    raise ValueError(op)

@lru_cache(maxsize=20000)
def profile(tree, names, named_only=False):
    gap = 2**quantifiers(tree)
    values = []
    for r in types(len(names)):
        env = {v:i*gap for v,i in zip(names,r)}
        values.append(evaluate(tree,env,set(env.values()) if named_only else None,gap))
    return tuple(values)

def canonical(bits,n):
    rows = types(n)
    table = dict(zip(rows,bits))
    best = min(tuple(table[tuple(v[i] for i in p)] for v in rows)
               for p in permutations(range(n)))
    return f'arity{n}:' + ''.join(str(int(x)) for x in best)

def classify(row, rec):
    if 'length' in rec['stop_reason'].lower() or 'max' in rec['stop_reason'].lower():
        return 'truncated'
    try:
        response = parse(rec['prediction'])
    except ValueError:
        return 'invalid_format'
    names = tuple(sorted(free(parse(row['input']))))
    if quantifiers(response) or not free(response) <= set(names):
        return 'invalid_contract'
    return 'correct' if profile(response,names)==profile(parse(row['target']),names) else 'semantic_error'
