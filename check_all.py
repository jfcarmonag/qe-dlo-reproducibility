"""Offline verification for the arXiv candidate. Pass an empty output path."""
from pathlib import Path
from subprocess import run
import sys, json, csv, argparse
if not __debug__:
    raise RuntimeError("Run Python without -O.")
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('output',type=Path,help='a directory that does not yet exist')
p.add_argument('--full',action='store_true',help='also rescore, rebuild graphs and cross-check all final quantifier assignments with Z3')
args=p.parse_args()
out=args.output.resolve()
out.mkdir(parents=True,exist_ok=False)
def execute(script,*params):
    run([sys.executable,'-B',str(root/script),*map(str,params)],cwd=root,check=True)
execute('reproduce.py','--output',out/'original',*(['--full'] if args.full else []))
execute('quantifier_audit.py',root,out,*(['--z3'] if args.full else []))
execute('paired_audit.py',root,out)
execute('split_audit.py',root,out)
def read(name):return json.loads((out/name).read_text())
d=read('sensitivity.json')['confirmatory']
assert [d[x] for x in ('n','nq','sensitive','any_single','joint_only','invariant','n_masks')]==[200,600,118,85,2,113,1960]
if args.full:assert d['z3_mask_comparisons']==1960
r={x['model']:x for x in csv.DictReader((out/'subgroups.csv').open()) if x['split']=='confirmatory' and x['group']=='sensitive'}
stats=read('paired.json')
for model in ['qwen','nemotron']:
    row=r[model]
    q=model=='qwen'
    assert [int(row[k]) for k in ('n','rule','n_nonconstant','named')]==[87,34,69,60]
    assert [int(row[k]) for k in ('base_correct','tuned_correct','sft_hit_rule_miss','sft_miss_rule_hit')]==([6,115,64,51] if q else [5,110,62,54])
    cis=[float(row[f'{m}_{j}'])*100 for m in ('gain','sft_minus_rule') for j in ('est','lo','hi')]
    assert all(abs(x-y)<.0051 for x,y in zip(cis,([37.16,27.64,46.43,4.98,-7.53,17.22] if q else [36.40,26.75,46,3.07,-9.40,15.36])))
    p=stats[model+'_confirmatory']
    t=p['sft_views']['commute']
    assert [t[x] for x in ['valid_pairs','diff_meaning','diff_when_both_wrong']]==([595,259,101] if q else [599,293,92])
    assert abs(100*p['format_sensitivity']['worst_gain_if_every_invalid_base_were_correct']-(35.33 if q else 24.17))<.0051
    print(model,'sensitive subset, gain and 95% interval vs. starting checkpoint / vs. substitution (pp)',*[round(x,2) for x in cis])
d=read('split.json')
assert [d['sensitivity'][s]['removed'] for s in ['validation','test','confirmatory']]==[10,6,0]
assert len(d['shared_components']['joint'])==4
for key,n,c in [('after_dedup',8598,3503),('earlier_selected',2560,301),('fresh_candidates',4211,1874),('fresh_eligible',3165,1397)]:
    assert [d['sampling'][key][j] for j in ['n','constant']]==[n,c]
for k,v in [('qwen_base',81),('qwen_sft',80),('nemotron_base',66),('nemotron_sft',64)]:
    assert sum(d['constant_answers'][k]['target_nonconstant_answer_'+a] for a in ('true','false'))==v
print('PASS including exploratory checks'+(' and full verification' if args.full else ''))

