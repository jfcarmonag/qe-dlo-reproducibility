"""Recompute the paper's estimates, tables and figure offline."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys
import numpy as np

import analysis as a
from audit import audit_formulas, audit_graphs, equality_swaps, save
from check import check, DATA, BASE
from src.diverse_execution_contract import score
from src.diverse_qe_probe import parse_surface, signature, certify
from src.diverse_qe_library import library_summary
from tables import render

def offline(event, args):
    if event in ('socket.connect','socket.getaddrinfo','socket.bind'):
        raise RuntimeError('The analysis does not use the network.')

def verify_files():
    for line in (BASE/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split('  ',1)
        assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==digest, name

def subgroups(data, outcomes, split, failures):
    rows = a.originals(data[split])
    index = {(r['source_id'],r['view']):r for r in data[split]}
    bs = a.FamilyBootstrap(rows,2026091941+int(split=='confirmatory'))
    keys = {r['target_semantic_key'] for r in data['train']}
    constant = np.array([r['diagnostics']['constant'] for r in rows])
    core = np.array([r['diagnostics']['nonconstant_nonvacuous_not_copyable'] for r in rows])
    seen = np.array([r['target_semantic_key'] in keys for r in rows])
    nonconstant_block = np.array([any(b['constant'] is False for b in r['diagnostics']['quantified_blocks']) for r in rows])
    assert all(r['diagnostics']['block_diagnostics_unresolved']==0 for r in rows)
    masks = {'constant':constant, 'nonconstant':~constant, 'core':core, 'stricter':core & nonconstant_block,
             'target_key_seen':seen, 'target_key_unseen':~seen,
             'miss_first':np.array([r['id'] in failures for r in rows])}
    record={'groups':{},'output_quality':{},'paired_counts':{},'presentations':{},'controls':[]}
    swaps=[equality_swaps(parse_surface(r['input']),parse_surface(index[r['id'],'bound_rename']['input'])) for r in rows]
    record['sources_with_equality_swaps']=sum(n>0 for n in swaps)
    record['all_blocks_constant']=int((~nonconstant_block).sum())
    record['constant_values']=dict(Counter(str(signature(parse_surface(r['target']))[0]) for r in rows if r['diagnostics']['constant']))
    for m in a.MODELS:
        def get(r,seed,v='original'):
            return outcomes[f'{m}-{seed}-{split}'][index[r['id'],v]['id']]
        y = np.array([[get(r,seed)['metrics']['correct'] for seed in ('base',)+a.SEEDS] for r in rows],float)
        base,fit=y[:,0],y[:,1:].mean(axis=1)
        for label,mask in masks.items():
            estimates = a.summarize(bs,np.column_stack([base,fit,fit-base]),mask,macro=False)
            group=record['groups'].setdefault(label,{'n':int(mask.sum()),'models':{}})
            group['models'][m]=dict(zip(('base','trained','gain'),estimates))
        record['output_quality'][m]={str(s):dict(Counter(get(r,s)['metrics']['status'] for r in rows)) for s in ('base',)+a.SEEDS}
        for condition,seeds in [('base',['base']), ('tuned',a.SEEDS)]:
            status=[tuple(get(r,s,v)['metrics']['correct'] for v in a.VIEWS) for r in rows for s in seeds]
            counts=Counter(map(sum,status))
            record['presentations'][m+'_'+condition]=[counts[0],counts[1]+counts[2],counts[3]]
            record['paired_counts'][m+'_'+condition]=dict(Counter(
                ('both' if x and z else 'lost' if x else 'gained' if z else 'neither')
                for (x,_,z),r in zip(status,(r for r in rows for s in seeds))
                if r['input']!=index[r['id'],'commute']['input']))
        for r in rows:
            if r['input']==index[r['id'],'commute']['input']:
                for seed in ('base',)+a.SEEDS:
                    pair=[get(r,seed,v) for v in ('original','commute')]
                    record['controls'].append({'id':r['id'],'model':m,'seed':seed,
                        'input':r['input'],'outputs':[z['prediction'] for z in pair],
                        'correct':[z['metrics']['correct'] for z in pair]})
    return record

def verify_scores(data, outcomes, guesses):
    @lru_cache(None)
    def rescore(text,target,answer,truncated):
        return score({'input':text,'target':target},answer,truncated=truncated)
    lookup={(s,r['id']):r for s,items in data.items() for r in items}
    for stage,items in outcomes.items():
        s='smoke' if stage.startswith('smoke-') else stage.split('-')[-1]
        for row in items.values():
            source=lookup[s,row['id']]
            trunc=any(t in row['stop_reason'].lower() for t in ('length','max'))
            assert rescore(source['input'],source['target'],row['prediction'],trunc)==row['metrics'],(stage,row['id'])
    for g in guesses:
        r=lookup[g['split'],g['id']]
        metrics=rescore(r['input'],r['target'],g['output'],False)
        assert metrics['contract'] and metrics['correct']==bool(int(g['first']))
    print('Original scorer agrees on all responses and substitution outputs.',flush=True)

def main():
    if not __debug__:
        raise RuntimeError('Run Python without -O.')
    sys.addaudithook(offline)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results'),help='new output directory')
    parser.add_argument('--full',action='store_true',help='also rescore with Z3, recheck construction and rebuild family graphs')
    args = parser.parse_args()
    verify_files()
    a.OUT=args.output
    a.OUT.mkdir(parents=True,exist_ok=False)
    data,outcomes,checks=check(a.OUT)
    with (a.OUT/'substitution.csv').open() as f:
        guesses=list(csv.DictReader(f))
    result,subs={},{}
    for s in ('confirmatory','test'):
        result[s]=a.analyze_split(s,data[s],outcomes)
        subs[s]=subgroups(data,outcomes,s,{r['id'] for r in guesses if r['split']==s and r['first']=='0'})
    save('estimates.json', result)
    save('breakdowns.json',subs)
    render(result,subs,a.OUT/'tables')
    files=json.loads((BASE/'reference/table_hashes.json').read_text())
    assert len(files)==12 and set(files)=={p.name for p in (a.OUT/'tables').glob('*.tex')}
    for f,digest in files.items():
        assert hashlib.sha256((a.OUT/'tables'/f).read_bytes()).hexdigest()==digest,f
    print('All 12 LaTeX tables match.',flush=True)
    with (a.OUT/'figure.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['condition','none','one_or_two','all_three','none_pct','one_or_two_pct','all_three_pct'])
        for key,counts in subs['confirmatory']['presentations'].items():
            w.writerow([key,*counts,*[f'{100*n/sum(counts):.1f}' for n in counts]])
    assert (a.OUT/'figure.csv').read_text()==(BASE/'reference/figure.csv').read_text()
    library=DATA/'construction/library_step2'
    entries=a.read_rows(library/'library.jsonl')
    proposals=a.read_rows(library/'construction.jsonl')
    totals=library_summary(entries,proposals)['totals']
    assert (len(proposals),len(entries),totals['semantic_classes_by_arity_and_permutation'],totals['nonconstant_classes'],totals['nonconstant_entries'])==(4096,2027,162,152,633)
    save('library.json',totals)
    if args.full:
        verify_scores(data,outcomes,guesses)
        audit_formulas(data)
        for row in entries:
            assert certify(parse_surface(row['formula']),parse_surface(row['anchor']))=='equivalent',row['id']
        print('Library entries verified.',flush=True)
        audit_graphs()
    verify_files()
    print('PASS',flush=True)

if __name__=='__main__':
    main()
