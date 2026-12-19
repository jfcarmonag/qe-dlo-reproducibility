"""Rebuild sampling counts, check two graph definitions and re-evaluate model
selection after excluding validation items later linked to training.
Takes the public supplement directory and an output directory. Offline only.
"""
import csv,json,sys,hashlib
from collections import defaultdict,Counter
from pathlib import Path
from statistics import mean
root=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
sys.path.insert(0,str(root))
import semantics as sm
from src.balance_diverse_qe import select_balanced,unique_rows
base=root/'data'
def read(fn):
    return list(map(json.loads,(base/(fn+'.jsonl')).read_text().splitlines()))
def con(fn):return read('construction/'+fn)
def tally(rows):
    c=sum(r['target_constant'] if 'target_constant' in r else r['diagnostics']['constant'] for r in rows)
    return dict(n=len(rows),constant=c,fraction=c/len(rows),roots=len(set(x['root_id'] for x in rows)))
def tab(groups):
    return {root_id:g['id'] for g in groups for root_id in g['root_ids']}
def avg(rows,v):
    scores=defaultdict(list)
    for r in rows:
        scores[r['Q'],r['metrics']['A']].append(v(r))
    assert len(scores)==10
    return dict(micro=mean(v(r) for r in rows),macro=mean(mean(x) for x in scores.values()))
def save_csv(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
splits=('train','validation','test','confirmatory')
data={s:[r for r in read(s) if r.get('view','original')=='original'] for s in splits}
roots=con('expanded_step5/examples')
old={r['root_id'] for r in roots}
pool=con('expanded_step5/states')+con('balanced_step6/added_states')
selected=con('balanced_step6/selected')
assert select_balanced(pool)==selected
assert {r['id'] for r in selected}=={r['id'] for s in splits[:3] for r in data[s]}
fresh=con('confirmatory/states')
og=tab(con('partitions_step7/groups'))
joint=tab(con('confirmatory/groups'))
blocked={joint[k] for k in old}
eligible=[k for k in fresh if joint[k['root_id']] not in blocked]
assert {r['id'] for r in data['confirmatory']} <= {r['id'] for r in eligible}
counts={name:tally(rows) for name,rows in [
    ('earlier_roots',roots),('earlier_candidates',pool),('after_dedup',unique_rows(pool)),
    ('earlier_selected',selected),('fresh_roots',con('confirmatory/roots')),
    ('fresh_candidates',fresh),('fresh_eligible',eligible)]+list(data.items())}
record={'sampling':counts,'shared_components':{},'sensitivity':{},'constant_answers':{}}
impacted=[]
for roots_map,ss,g in [(og,splits[:3],'original'),(joint,splits,'joint')]:
    buckets=defaultdict(list)
    for s in ss:
        for r in data[s]:
            group=roots_map[r['root_id']]
            if (g=='original' or s=='confirmatory'):assert group==r['split_family_id']
            buckets[group].append((s,r))
    mixed={k:dict(Counter(s for s,r in v)) for k,v in buckets.items() if len(set(s for s,r in v))>1}
    record['shared_components'][g]=mixed
    if g=='original':assert not mixed
    for k in mixed:
        assert 'confirmatory' not in mixed[k]
        for s,r in buckets[k]:
            impacted.append(dict(id=r['id'],split=s,original_component=r['split_family_id'],joint_component=k))
save_csv('joint_graph.csv',impacted)
pred={(r['stage'],r['id']):r for r in read('responses')}
seeds=('2026091801','2026091802','2026091803')
training={joint[r['root_id']] for r in data['train']}
for s in splits[1:]:
    rr=[r for r in data[s] if joint[r['root_id']] not in training]
    ms=record['sensitivity'][s]={'n':len(rr),'removed':len(data[s])-len(rr)}
    for m in ['nemotron','qwen']:
        for phase in (['epoch1','epoch2'] if s=='validation' else ['base','sft']):
            runs=[m+'-base-'+s] if phase=='base' else [m+'-'+seed+'-'+(phase+'-' if s=='validation' else '')+s for seed in seeds]
            score=lambda r:mean(int(pred[j,r['id']]['metrics']['correct']) for j in runs)
            ms[m+'_'+phase]=avg(rr,score)
            if s=='confirmatory':
                answer_types=Counter()
                for r in rr:
                    names=tuple(sorted(sm.free(sm.parse(r['input']))))
                    target='constant' if r['diagnostics']['constant'] else 'nonconstant'
                    for j in runs:
                        x=pred[j,r['id']]
                        if x['metrics']['status'] not in ('correct','semantic_error'):
                            result='invalid'
                        else:
                            v=sm.profile(sm.parse(x['prediction']),names)
                            result=('true' if v[0] else 'false') if len(set(v))==1 else 'nonconstant'
                        answer_types[(target,result)]+=1
                record['constant_answers'][m+'_'+phase]={'target_'+k+'_answer_'+v:n for (k,v),n in sorted(answer_types.items())}
        if s=='validation':
            for metric in ['macro','micro']:
                best=1+int(ms[m+'_epoch2'][metric]>ms[m+'_epoch1'][metric])
                assert best==json.loads((base/'training.json').read_text())[m]['selection']['epoch']
print('No overlap in original development graph. Cross-split components in joint graph:',len(record['shared_components']['joint']))
print('Validation selections unchanged. Final cases retained:',record['sensitivity']['confirmatory']['n'])
(out/'split.json').write_text(json.dumps(record,indent=2)+'\n')

