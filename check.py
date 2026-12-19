"""Offline cross-check, including the exploratory substitution diagnostics."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from semantics import canonical, classify, free, parse, profile, render, substitute, quantifiers

BASE = Path(__file__).resolve().parent
DATA = BASE/'data'
MODELS = ('nemotron','qwen')
SEEDS = (2026091801,2026091802,2026091803)
SPLITS = ('train','validation','test','confirmatory','smoke')

def rows(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)

def check(out, full=True):
    if not __debug__:
        raise RuntimeError('Run Python without -O.')
    data = {s:list(rows(DATA/(s+'.jsonl'))) for s in SPLITS}
    index = {s:{r['id']:r for r in items} for s,items in data.items()}
    expected = {}
    training = json.loads((DATA/'training.json').read_text())
    for m in MODELS:
        for s in ('test','confirmatory','validation'):
            expected[f'{m}-base-{s}']=s
        for seed in SEEDS:
            for e in (1,2):
                expected[f'{m}-{seed}-epoch{e}-validation']='validation'
            for s in ('test','confirmatory'):
                expected[f'{m}-{seed}-{s}']=s
        for stage in ('base','trained'):
            expected[f'smoke-{m}-{stage}']='smoke'
    results = defaultdict(dict)
    for rec in rows(DATA/'responses.jsonl'):
        stage = rec['stage']
        s = expected[stage]
        r = index[s][rec['id']]
        assert rec['source_id']==r.get('source_id',r['id']) and rec['view']==r.get('view','original')
        assert rec['split_family_id']==r['split_family_id'] and rec['model'] in stage.split('-')
        assert rec['id'] not in results[stage] and len(rec['raw_token_ids'])==rec['output_tokens']<=256
        status = classify(r,rec)
        assert status==rec['metrics']['status'] and rec['metrics']['correct']==(status=='correct'), (stage, r['id'], status,rec['metrics'])
        results[stage][r['id']]=rec
    for stage,s in expected.items():
        assert set(results[stage])==set(index[s])
    assert sum(map(len,results.values()))==18300
    print('All 18,300 response classifications agree.',flush=True)
    for m in MODELS:
        correct = [sum(rec['metrics']['correct'] for seed in SEEDS
                       for rec in results[f'{m}-{seed}-epoch{e}-validation'].values()) for e in (1,2)]
        select = training[m]['selection']
        assert 1+int(correct[1]>correct[0])==select['epoch']
        assert all(abs(c/930-select['validation_accuracy'][str(i+1)])<1e-10 for i,c in enumerate(correct))
        print(m,'validation correct out of 930 per epoch',correct,'selected',select['epoch'])
    summary = {}
    detail = []
    for split in ('confirmatory','test'):
        counts = defaultdict(Counter)
        for r in data[split]:
            if r['view']!='original': continue
            t = parse(r['input'])
            names = tuple(sorted(free(t)))
            gold = profile(parse(r['target']),names)
            assert 2<=len(names)<=4 and canonical(gold,len(names))==r['target_semantic_key']
            assert profile(t,names)==gold
            c = len(set(gold))==1
            assert c==r['diagnostics']['constant']
            guess = substitute(t,names[0])
            answer = render(guess)
            assert parse(answer)==guess and quantifiers(guess)==0 and free(guess)<=set(names)
            first = profile(guess,names)==gold
            active = profile(t,names,True)==gold
            strict = not c and not r['diagnostics']['copyable_qf_subformula'] and not r['diagnostics']['all_quantified_blocks_constant']
            fields={'n':1, 'first':int(first), 'named':int(active)}
            for m in MODELS:
                for seed in ('base',)+SEEDS:
                    fields[f'{m}_{seed}']=int(results[f'{m}-{seed}-{split}'][r['id']]['metrics']['correct'])
            for group,include in [('all',True), ('constant',c), ('nonconstant',not c), ('strict',strict),
                                  ('miss_first',not first), ('miss_named',not active), ('miss_both',not (first or active))]:
                if include: counts[group].update(fields)
            detail.append(dict(split=split,id=r['id'],first_variable=names[0],output=answer,**fields))
        summary[split]=dict(counts)
    assert summary['confirmatory']['all']['first']==147 and summary['confirmatory']['all']['named']==173
    with (out/'substitution.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(detail[0]))
        w.writeheader()
        w.writerows(detail)
    (out/'substitution.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('Final set: 147/200 correct by single substitution, 173/200 by restricted evaluation.',flush=True)
    if full:
        for s in SPLITS:
            for r in data[s]:
                t = parse(r['input'])
                names = tuple(sorted(free(t)))
                assert profile(t,names)==profile(parse(r['target']),names),r['id']
        print('All input formulas and targets agree on every weak order type.',flush=True)
    return data,results,summary

if __name__=='__main__':
    import sys
    out = Path(sys.argv[1] if len(sys.argv)>1 else 'checks')
    out.mkdir(parents=True,exist_ok=True)
    check(out)
