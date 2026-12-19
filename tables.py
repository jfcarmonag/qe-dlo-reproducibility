"""Original table renderers with parameters provided by the offline driver."""
from collections import Counter
MODELS = ('nemotron', 'qwen')
LABEL = {'nemotron': 'Nemotron', 'qwen': 'Qwen'}


def pct(x):
    return f'{100*x:.2f}'


def ci(x):
    return '[' + ', '.join(pct(v) for v in x['ci95']) + ']'


def render(RESULTS,SUBGROUPS,TABLES):
    def table(name, columns, header, rows):
        text = '\\begin{tabular}{' + columns + '}\n\\toprule\n' + header + r' \\' + '\n\\midrule\n'
        for row in rows:
            text += ' & '.join(map(str, row)) + r' \\' + '\n'
        text += '\\bottomrule\n\\end{tabular}\n'
        (TABLES / name).write_text(text)
    
    
    TABLES.mkdir(parents=True, exist_ok=True)
    final = RESULTS['confirmatory']
    table('primary.tex', 'lrrrr', 'Model & Base & Fine-tuned & Gain (pp) & 95\\% CI for gain',
          [[LABEL[m], pct(final['models'][m]['accuracy']['base']['estimate']),
            pct(final['models'][m]['accuracy']['trained']['estimate']),
            '+' + pct(final['models'][m]['accuracy']['gain']['estimate']),
            ci(final['models'][m]['accuracy']['gain'])] for m in MODELS])
    rows = []
    for g, label in [('constant', 'Constant'), ('nonconstant', 'Nonconstant'), ('core', 'Nonconstant, no copy')]:
        group = SUBGROUPS['confirmatory']['groups'][g]
        for m in MODELS:
            v = group['models'][m]
            rows.append([label, group['n'], LABEL[m], pct(v['base']['estimate']), pct(v['trained']['estimate']),
                         '+' + pct(v['gain']['estimate']), ci(v['gain'])])
    table('subgroups.tex', 'lrlrrrr', 'Target group & $n$ & Model & Base & Tuned & Gain & 95\\% CI', rows)
    rows = []
    for view, label in [('bound_rename', 'Rename'), ('commute', 'Reorder')]:
        for m in MODELS:
            v = final['models'][m]['rewrites'][view]['conditions']['trained']
            rows.append([label, LABEL[m], *[pct(v[k]['estimate']) for k in ('both_correct','loss','gain','both_wrong','flip','net_change')]])
    table('transitions.tex', 'llrrrrrr', 'Change & Model & Both & Lost & Gained & Neither & Changed & Net', rows)
    rows = []
    for q, alt in [(q, alt) for q in range(1, 5) for alt in range(q)]:
        values = [next(r for r in final['cells'] if r['model']==m and r['Q']==q and r['A']==alt) for m in MODELS]
        rows.append([q, alt, 20, pct(values[0]['trained']['estimate']), ci(values[0]['trained']),
                     pct(values[1]['trained']['estimate']), ci(values[1]['trained'])])
    table('cells.tex', 'rrrrlrl', '$Q$ & $A$ & $n$ & Nemotron & 95\\% CI & Qwen & 95\\% CI', rows)
    rows = []
    for split, label in [('test','Development'), ('confirmatory','Final')]:
        for m in MODELS:
            v = RESULTS[split]['models'][m]['accuracy']
            rows.append([label, LABEL[m], pct(v['base']['estimate']), *[pct(v['trained_seeds'][str(seed)]) for seed in (2026091801,2026091802,2026091803)], pct(v['trained']['estimate'])])
    table('seeds.tex', 'llrrrrr', 'Dataset & Model & Base & Seed 1 & Seed 2 & Seed 3 & Mean', rows)
    rows = []
    for m in MODELS:
        quality = SUBGROUPS['confirmatory']['output_quality'][m]
        for label, seeds in [('Base',['base']), ('Tuned',[str(s) for s in (2026091801,2026091802,2026091803)])]:
            statuses = sum((Counter(quality[s]) for s in seeds), Counter())
            rows.append([LABEL[m], label, sum(statuses.values()), *[statuses[k] for k in ('correct','semantic_error','invalid_format','invalid_contract','truncated')]])
    table('quality.tex', 'llrrrrrr', 'Model & Condition & Outputs & Correct & Semantic & Format & Contract & Cut off', rows)

    rows = []
    strict = SUBGROUPS['confirmatory']['groups']['stricter']
    for m in MODELS:
        v = strict['models'][m]
        rows.append([LABEL[m],strict['n'],pct(v['base']['estimate']),pct(v['trained']['estimate']),
                     pct(v['gain']['estimate']),ci(v['gain'])])
    table('stricter.tex','lrrrrl',r'Model & $n$ & Base & Tuned & Gain & 95\% CI',rows)
    rows=[]
    for view,label in [('bound_rename','Rename'),('commute','Reorder')]:
        for m in MODELS:
            for condition,clabel in [('base','Base'),('trained','Tuned')]:
                v=RESULTS['confirmatory']['models'][m]['rewrites'][view]['conditions'][condition]
                rows.append([label,LABEL[m],clabel,pct(v['flip']['estimate']),ci(v['flip']),
                             pct(v['loss_given_original_correct']['estimate']),ci(v['loss_given_original_correct'])])
    table('reliability.tex','lllrlrl',r'Change & Model & Condition & Changed & 95\% CI & Cond. loss & 95\% CI',rows)
    for metric,label in [('C','$C$'),('V','$V$'),('implication_count',r'$n_{\to}$')]:
        rows=[]
        for r in RESULTS['confirmatory']['profiles']:
            if r['model']=='nemotron' and r['metric']==metric:
                qw=next(x for x in RESULTS['confirmatory']['profiles'] if x['model']=='qwen' and x['metric']==metric and x['value']==r['value'])
                rows.append([int(r['value']),r['n'],pct(r['trained']),pct(qw['trained'])])
        table(f'connectives_{metric}.tex','rrrr',label+r' & $n$ & Nemotron & Qwen',rows)

    from analysis import read_rows, PACKAGE as BENCHMARK
    table_rows=[]
    for split,label in [('train','Training'),('validation','Validation'),('test','Development test'),('confirmatory','Final evaluation')]:
        rows=[r for r in read_rows(BENCHMARK / f'{split}.jsonl') if r.get('view','original')=='original']
        cells=Counter((r['metrics']['Q'],r['metrics']['A']) for r in rows)
        assert len(cells)==10 and len(set(cells.values()))==1
        const=sum(r['diagnostics']['constant'] for r in rows)
        record={'sources':len(rows),'families':len({r['split_family_id'] for r in rows}),
                'per_cell':next(iter(cells.values())), 'target_keys':len({r['target_semantic_key'] for r in rows}),
                'constant_targets':const,'constant_percentage':100*const/len(rows)}
        table_rows.append([label,f'{len(rows):,}',record['families'],record['per_cell'],record['target_keys'],
                           f'{const} ({100*const/len(rows):.1f}'+r'\%)'])
    content=(r'\begin{tabular}{lrrrrr}'+'\n'+r'\toprule'+'\n'+
           r'Split & Sources & Families & Per cell & Target keys & Constant'+' '+r'\\'+'\n'+r'\midrule'+'\n')
    content+=''.join(' & '.join(map(str,row))+' '+r'\\'+'\n' for row in table_rows)
    content+=r'\bottomrule'+'\n'+r'\end{tabular}'+'\n'
    
    (TABLES/'composition.tex').write_text(content)
