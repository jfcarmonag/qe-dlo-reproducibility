"""Exploratory diagnostics on the released QE archive. Python 3.12, no network.
Run: python -B quantifier_audit.py path/to/QE-supplement outdir [--z3]
Uses the supplement's independent parser. The new evaluator enumerates ALL
assignments of E/A to the Q binders simultaneously using packed bits.
Every result is a property of a formula, not an inference about the model.
"""
import argparse, csv, json, sys, hashlib
from pathlib import Path
from functools import lru_cache
from itertools import permutations
from collections import Counter, defaultdict

def weak(v):
    ix={a:i for i,a in enumerate(sorted(set(v)))}
    return tuple(ix[a] for a in v)

@lru_cache(maxsize=20000)
def support(t):
    op=t[0]
    if op in ('<','='): return tuple(sorted(set(t[1:])))
    if op in ('A','E'): return tuple(x for x in support(t[2]) if x!=t[1])
    return tuple(sorted(set().union(*(support(c) for c in t[1:]))))

def spectrum(t,names):
    """Bit m of a word is truth under swaps marked by bit mask m, in pre-order.
    Quantifiers are eliminated bottom-up by projection over one-point extensions
    of the weak order on just the parameters needed at the current node.
    """
    q=sm.quantifiers(t)
    k=1<<q
    allbits=(1<<k)-1
    labels=[]
    def compile_node(node):
        op=node[0]
        scope=support(node)
        if op in ('True','False'):
            return lambda env: allbits if op=='True' else 0
        if op in ('<','='):
            a,b=node[1:]
            return lambda env: allbits if (env[a]<env[b] if op=='<' else env[a]==env[b]) else 0
        if op in ('E','A'):
            i=len(labels)
            labels.append(op)
            choose_any=sum(1<<m for m in range(k) if ((m>>i)&1)==int(op=='A'))
            name=node[1]
            child=compile_node(node[2])
            @lru_cache(None)
            def project(ranks):
                # Even = a point, odd = a cut, including both unbounded cuts.
                env={a:2*r for a,r in zip(scope,ranks)}
                any_word,all_word=0,allbits
                for val in range(-1, 2*len(set(ranks))):
                    env[name]=val
                    w=child(env)
                    any_word |= w
                    all_word &= w
                return (choose_any & any_word) | (all_word & (allbits ^ choose_any))
            return lambda env: project(weak(tuple(env[v] for v in scope)))
        x=compile_node(node[1])
        if op=='~': return lambda env: allbits ^ x(env)
        y=compile_node(node[2])
        if op=='&': return lambda env:x(env) & y(env)
        if op=='|': return lambda env:x(env) | y(env)
        if op=='->': return lambda env:(allbits ^ x(env)) | y(env)
        raise ValueError(op)
    val=compile_node(t)
    words=[val(dict(zip(names,row))) for row in sm.types(len(names))]
    assert len(labels)==q
    return [tuple(bool(w & (1<<m)) for w in words) for m in range(k)]

def effective_key(bits,n):
    """Discard arguments whose value cannot affect the truth function in DLO.
    A variable is redundant iff projection onto the remaining arguments is
    functional on truth values. Repeat until no projection is possible.
    """
    while n:
        for i in range(n):
            dd={}
            for row,v in zip(sm.types(n),bits):
                key=weak(row[:i]+row[i+1:])
                if dd.setdefault(key,v)!=v: break
            else:
                n-=1
                bits=tuple(dd[k] for k in sm.types(n))
                break
        else: break
    return sm.canonical(bits,n)

def flip(t,m):
    pos=iter(range(sm.quantifiers(t)))
    def visit(t):
        op=t[0]
        if op in ('<','=','True','False'):return t
        if op in ('A','E'):
            i=next(pos)
            return (('A' if op=='E' else 'E') if m&(1<<i) else op, t[1],visit(t[2]))
        return (op,*(visit(c) for c in t[1:]))
    return visit(t)

def z3expr(t,z3):
    op=t[0]
    if op in ('True','False'): return z3.BoolVal(op=='True')
    if op in ('<','='):
        a,b=map(z3.Real,t[1:])
        return a<b if op=='<' else a==b
    if op in ('A','E'):
        quant=z3.ForAll if op=='A' else z3.Exists
        return quant([z3.Real(t[1])],z3expr(t[2],z3))
    return {'~':z3.Not,'|':z3.Or,'&':z3.And,'->':z3.Implies}[op](*(z3expr(c,z3) for c in t[1:]))

def z3check(t,goal,truth,z3):
    """Independent equivalence to the goal, over the reals, for each mask."""
    target=z3expr(goal,z3)
    for m,result in enumerate(truth):
        g=z3.Xor(target,z3expr(flip(t,m),z3))
        s=z3.TryFor(z3.Then('simplify','qe2','smt'),3000).solver()
        s.add(g)
        verdict=s.check()
        if verdict==z3.unknown:
            s=z3.Solver()
            s.set(timeout=8000)
            s.add(g)
            verdict=s.check()
        assert verdict==(z3.unsat if result==truth[0] else z3.sat), (m,t,verdict)
    return len(truth)

def dump(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def scan(folder,out,verify):
    if verify: import z3
    training=set()
    essential=set()
    targets=set()
    groups={}
    allrows=[]
    for split in ('train','validation','test','confirmatory'):
        rows=[json.loads(x) for x in (folder/'data'/(split+'.jsonl')).read_text().splitlines()]
        rows=[x for x in rows if x.get('view','original')=='original']
        mcount=0
        audits=[]
        for r in rows:
            t=sm.parse(r['input'])
            target=sm.parse(r['target'])
            names=tuple(sorted(sm.free(t)))
            gold=sm.profile(target,names)
            q=sm.quantifiers(t)
            assert q==r['Q'] and q<=4 and names==support(t) and len(names)>=2
            bits=spectrum(t,names)
            assert bits[0]==gold
            changes=[bits[1<<j]!=gold for j in range(q)]
            recorded=r['diagnostics']['quantifier_flip_changes_meaning']
            assert all(a==b or b is None for a,b in zip(changes,recorded,strict=True))
            if verify and split=='confirmatory':mcount+=z3check(t,target,bits,z3)
            d=r['diagnostics']
            key=sm.canonical(gold,len(names))
            eff=effective_key(gold,len(names))
            assert key==r['target_semantic_key']
            if split=='train':
                training.add(key)
                essential.add(eff)
                targets.add(r['target'])
            # Both a fixed-name substitution and a restricted quantifier domain.
            sub=[sm.profile(sm.substitute(t,v),names)==gold for v in names]
            named=sm.profile(t,names,True)==gold
            nbits=len(set(bits))
            if nbits==1:
                # If every quantifier reassignment is equivalent, arbitrary
                # instantiation, including named-domain evaluation, must agree.
                assert all(sub) and named
            rec=dict(split=split,id=r['id'],family=r['split_family_id'],Q=q,A=r['metrics']['A'],
                     constant=int(len(set(gold))==1), n_free=len(names), n_effective=int(eff[5]),
                     original_key=key, effective_key=eff, seen=int(key in training), seen_effective=int(eff in essential),
                     exact_target=int(r['target'] in targets),
                     copy=int(d['copyable_qf_subformula']),all_blocks_constant=int(d['all_quantified_blocks_constant']),
                     strict=int(d['nonconstant_nonvacuous_not_copyable'] and not d['all_quantified_blocks_constant']),
                     flip_mask=''.join('1' if x else '0' for x in changes), n_sensitive=sum(changes),
                     old_missing=recorded.count(None),versions=len(bits),n_meanings=nbits,
                     n_different=sum(x!=gold for x in bits),first=int(sub[0]),last=int(sub[-1]),
                     single_variable_rate=sum(sub)/len(names),named=int(named))
            audits.append(rec)
        summary=dict(n=len(audits),nq=sum(r['Q'] for r in audits),sensitive=sum(r['n_sensitive'] for r in audits),
                     any_single=sum(r['n_sensitive']>0 for r in audits),all_single=sum(r['n_sensitive']==r['Q'] for r in audits),
                     invariant=sum(r['n_meanings']==1 for r in audits),n_masks=sum(r['versions'] for r in audits),
                     n_unchanged_combinations=sum(r['versions']-r['n_different']-1 for r in audits),
                     joint_only=sum(r['n_meanings']>1 and not r['n_sensitive'] for r in audits),
                     unresolved_in_archive=sum(r['old_missing'] for r in audits),
                     z3_mask_comparisons=mcount,first=sum(r['first'] for r in audits),named=sum(r['named'] for r in audits),
                     n_seen=sum(r['seen'] for r in audits),n_seen_effective=sum(r['seen_effective'] for r in audits),
                     n_eff_keys=len(set(r['effective_key'] for r in audits)),n_keys=len(set(r['original_key'] for r in audits)),
                     n_overlap_exact=sum(r['exact_target'] for r in audits))
        allrows.extend(audits)
        groups[split]=summary
        print(split,summary,flush=True)
    dump(out/'sensitivity.csv',allrows)
    (out/'sensitivity.json').write_text(json.dumps(groups,indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('supplement',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--z3',action='store_true')
    opts=ap.parse_args()
    sys.path.insert(0,str(opts.supplement.resolve()))
    import semantics as sm
    opts.out.mkdir(exist_ok=True,parents=True)
    if not __debug__: raise RuntimeError('Run without -O')
    scan(opts.supplement,opts.out,opts.z3)

