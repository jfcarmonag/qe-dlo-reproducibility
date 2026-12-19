"""Exploratory paired, conditional estimates, reading only existing responses.
Run with Python 3.12 + NumPy. Run quantifier_audit.py first. Units: fractions.
Scores are computed using semantics.py from the source archive and checked against
its labels. The same family bootstrap draw keeps all conditions of each source.
"""
from pathlib import Path
import csv, json, sys
import numpy as np
from collections import defaultdict,Counter

root=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
sys.path.insert(0,str(root))
import semantics as sm

MODELS=['qwen','nemotron']
SEEDS=['base','2026091801','2026091802','2026091803']
VIEWS=['original','bound_rename','commute']
nboot=20000
def read(s):
    return [json.loads(j) for j in (root/'data'/(s+'.jsonl')).read_text().splitlines()]
def dump(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def interval(est,r):
    finite=r[np.isfinite(r)]
    return dict(est=float(est),lo=float(np.quantile(finite,.025)),hi=float(np.quantile(finite,.975)),draws=len(finite))
audit={(r['split'],r['id']):r for r in csv.DictReader((out/'sensitivity.csv').open())}
responses={(r['stage'],r['id']):r for r in read('responses')}
report={}
summary=[]
by_source=[]
for split in ('confirmatory','test'):
    data=read(split)
    variants={(r['source_id'],r['view']):r for r in data}
    rows=sorted([r for r in data if r['view']=='original'],key=lambda z:z['id'])
    n=len(rows)
    meta=[audit[split,r['id']] for r in rows]
    col=lambda k:np.array([int(r[k]) for r in meta])
    inv=col('n_meanings')==1
    first,named=col('first'),col('named')
    nc=col('constant')==0
    one=col('n_sensitive')>=1
    un=col('seen')==0
    ueff=col('seen_effective')==0
    controls=np.array([variants[r['id'],'commute']['input']==r['input'] for r in rows])
    groups={'all':np.ones(n,bool),'invariant':inv,'sensitive':~inv,'one_flip':one,'requires_joint':~inv&~one,
            'all_flips_matter':col('n_sensitive')==col('Q'),'nonconstant':nc,
            'nonconstant_sensitive':nc & ~inv,'nonconstant_nocopy_sensitive':nc&~inv&(col('copy')==0),
            'constant':~nc,'strict':col('strict')==1,'strict_sensitive':(col('strict')==1)&~inv,
            'unseen':un,'unseen_effective':ueff,'sensitive_unseen_effective':ueff&~inv,
            'miss_first':first==0,'miss_named':named==0,'miss_both':(first==0)&(named==0)}
    ids,ix=np.unique([r['split_family_id'] for r in rows],return_inverse=True)
    B=np.random.default_rng(2026091942 if split=='confirmatory' else 2026091941)
    W=B.multinomial(len(ids),[1/len(ids)]*len(ids),nboot)[:,ix].astype(float)
    def paired(mask,values):
        x=np.column_stack(list(values.values()))
        w=W[:,mask]
        means=x[mask].mean(axis=0)
        denom=w.sum(axis=1,keepdims=True)
        totals=w@x[mask]
        rr=np.divide(totals,denom,out=np.full_like(totals,np.nan),where=denom>0)
        return {name:interval(estimate,reps) for name,estimate,reps in zip(values,means,rr.T)}
    for model in MODELS:
        key=model+'_'+split
        results=report[key]={}
        y=np.zeros((n,4,3),int)
        sigs=np.full(y.shape,None,object)
        valid=np.zeros_like(y)
        copied=np.zeros_like(y)
        exact=np.zeros_like(y)
        submatches=np.zeros_like(y)
        for i,row in enumerate(rows):
            t=sm.parse(row['input'])
            names=tuple(sorted(sm.free(t)))
            target=sm.profile(sm.parse(row['target']),names)
            guess=sm.profile(sm.substitute(t,names[0]),names)
            assert (target==guess)==bool(first[i])
            for v,view in enumerate(VIEWS):
                item=variants[row['id'],view]
                assert sm.profile(sm.substitute(sm.parse(item['input']),names[0]),names)==guess
                for j,seed in enumerate(SEEDS):
                    rec=responses[f'{model}-{seed}-{split}',item['id']]
                    status=sm.classify(item,rec)
                    assert status==rec['metrics']['status']
                    y[i,j,v]=int(status=='correct')
                    if status in ('correct','semantic_error'):
                        valid[i,j,v]=1
                        ans=sm.parse(rec['prediction'])
                        bits=sm.profile(ans,names)
                        sigs[i,j,v]=bits
                        exact[i,j,v]=int(ans==sm.parse(row['target']))
                        submatches[i,j,v]=int(bits==guess)
        a,b=y[:,0,0],y[:,1:,0].mean(axis=1)
        seed=y[:,1:,0]
        for i,r in enumerate(rows):
            by_source.append(dict(split=split,id=r['id'],family=r['split_family_id'],model=model,
                                  invariant=int(inv[i]),constant=int(not nc[i]),first=int(first[i]),named=int(named[i]),
                                  base=int(a[i]),sft1=int(seed[i,0]),sft2=int(seed[i,1]),sft3=int(seed[i,2]),
                                  wrong_same_as_wrong_sub=int(submatches[i,1:,0].sum()) if not first[i] else 0,
                                  exact_sft=int(exact[i,1:,0].sum()),all_three_views_sft=int(y[i,1:,:].all(axis=1).sum())))
        for label,mask in groups.items():
            if not mask.any():continue
            vals={'base':a,'sft':b,'gain':b-a,'sft_minus_rule':b-first,'all_three_base':y[:,0,:].all(axis=1)*1.,
                  'all_three_sft':y[:,1:,:].all(axis=2).mean(axis=1)}
            dct=paired(mask,vals)
            m=int(mask.sum())
            stats=dict(split=split,model=model,group=label,n=m,families=len(set(ix[mask])),n_nonconstant=int(nc[mask].sum()),
                    rule=int(first[mask].sum()),named=int(named[mask].sum()),base_correct=int(a[mask].sum()),
                    tuned_correct=int(seed[mask].sum()),seed1=int(seed[mask,0].sum()),seed2=int(seed[mask,1].sum()),
                    seed3=int(seed[mask,2].sum()), all_seeds_correct=int((b[mask]==1).sum()),
                    all_seeds_wrong=int((b[mask]==0).sum()), sft_exact_target=int(exact[mask,1:,0].sum()),
                    sft_new=int(seed[mask&(a==0)].sum()),sft_lost=int((1-seed[mask&(a==1)]).sum()),
                    sft_hit_rule_miss=int(seed[mask&(first==0)].sum()),sft_miss_rule_hit=int((1-seed[mask&(first==1)]).sum()),
                    sft_wrong_same_as_wrong_rule=int(submatches[mask&(first==0),1:,0].sum()))
            for measure,details in dct.items():
                for field,value in details.items():stats[measure+'_'+field]=value
            summary.append(stats)
        # Under the worst possible accounting, each invalid base response
        # could have been correct if only formatting had been repaired.
        bad=1-valid[:,0,0]
        results['format_sensitivity']=dict(n_invalid_base=int(bad.sum()),n_invalid_sft=int(3*n-valid[:,1:,0].sum()),
                           worst_gain_if_every_invalid_base_were_correct=float(np.mean(b-a-bad)),
                           both_always_valid=paired((bad==0)&(valid[:,1:,0].min(axis=1)==1),{'gain':b-a}))
        # The same input and same run is the pairing unit. For a semantic contrast
        # restrict jointly to triples where all three are valid (no invalid=wrong).
        for state,sl in [('base',slice(0,1)),('sft',slice(1,None))]:
            score=y[:,sl,:]
            pair=score[:,:,0:1]!=score[:,:,1:]
            triples=valid[:,sl,:].all(axis=2)
            x=sigs[:,sl,:]
            neq=x[:,:,0:1]!=x[:,:,1:]
            eligible=~controls
            comp={'reorder_minus_rename_flip':(pair[:,:,1].astype(float)-pair[:,:,0]).mean(axis=1),
                  'reorder_flip':pair[:,:,1].mean(axis=1),'rename_flip':pair[:,:,0].mean(axis=1),
                  'reorder_minus_rename_accuracy':(score[:,:,2]-score[:,:,1]).mean(axis=1)}
            stats=paired(eligible,comp)
            for v in (1,2):
                f=score[:,:,0]
                g=score[:,:,v]
                ok=(valid[:,sl,0]&valid[:,sl,v]).astype(bool)
                if v==2:ok=ok&eligible[:,None]
                wrong=ok & (f==0) & (g==0)
                stats[VIEWS[v]]=dict(valid_pairs=int(ok.sum()),diff_meaning=int((ok&neq[:,:,v-1]).sum()),
                         both_wrong=int(wrong.sum()),diff_when_both_wrong=int((wrong&neq[:,:,v-1]).sum()),
                         equal_when_both_wrong=int((wrong&~neq[:,:,v-1]).sum()),
                         correct_change_valid=int((ok&pair[:,:,v-1]).sum()))
            results[state+'_views']=stats
        # Conditional primary gain, resampling independently in each cell
        # only on final, where a row is a full family and cell sizes are fixed.
        if split=='confirmatory':
            assert len(ids)==200
            rng=np.random.default_rng(418226)
            diff=b-a
            sim=np.zeros(nboot)
            for q in range(1,5):
                for alt in range(q):
                    pick=diff[(col('Q')==q)&(col('A')==alt)]
                    assert len(pick)==20
                    sim+=rng.choice(pick,(nboot,20)).mean(axis=1)/10
            results['cell_stratified_gain']=interval(np.mean(diff),sim)
            results['drop_one_cell_gain']=[float(diff[~((col('Q')==q)&(col('A')==al))].mean()) for q in range(1,5) for al in range(q)]
        print(key,'paired sources verified',n)
dump(out/'subgroups.csv',summary)
dump(out/'outcomes.csv',by_source)
(out/'paired.json').write_text(json.dumps(report,indent=2)+'\n')

