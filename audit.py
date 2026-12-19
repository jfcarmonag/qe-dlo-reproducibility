"""Full semantic and structural checks from the original replay."""
from collections import Counter
import json
import numpy as np
import analysis as a
from src.diverse_qe_probe import certify, parse_surface, children, profile
from src.dlo_core import Equal, Less, Bool, Exists, ForAll
from src.compose_diverse_qe_library import state_diagnostics
from src.views import paired_views

CONSTRUCTION = a.PACKAGE/'construction'

def read(path):
    return json.loads(path.read_text())

def save(name,data):
    (a.OUT/name).write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')

def equivalent_json(actual, expected, location='root'):
    if isinstance(actual, dict):
        a.require(actual.keys() == expected.keys(), f'Keys differ: {location}')
        for key in actual:
            equivalent_json(actual[key], expected[key], f'{location}/{key}')
    elif isinstance(actual, list):
        a.require(len(actual) == len(expected), f'Length differs: {location}')
        for i, (left, right) in enumerate(zip(actual, expected)):
            equivalent_json(left, right, f'{location}/{i}')
    elif isinstance(actual, float):
        a.require(abs(actual - expected) < 1e-12, f'Value differs: {location}: {actual} vs {expected}')
    else:
        a.require(actual == expected, f'Value differs: {location}')

def audit_formulas(data):
    families, counts = {}, {}
    for split in ('train', 'validation', 'test', 'confirmatory'):
        rows = data[split]
        source = a.originals(rows)
        families[split] = {r['split_family_id'] for r in source}
        for row in rows:
            f, target = parse_surface(row['input']), parse_surface(row['target'])
            a.require(certify(f, target) == 'equivalent', f'Data equivalence: {split}/{row["id"]}')
        for row in source:
            f, target = parse_surface(row['input']), parse_surface(row['target'])
            a.require(profile(f) == row['metrics'], f'Complexity metrics: {row["id"]}')
            diagnostic = json.loads(json.dumps(state_diagnostics(f, target)))
            a.require(diagnostic == row['diagnostics'], f'Diagnostics: {row["id"]}')
        if split in ('test','confirmatory'):
            viewmap = {(r['source_id'],r['view']):r for r in rows}
            a.require(len(viewmap) == 3 * len(source), 'Variant count')
            for row in source:
                replay_views = {v['view']:v for v in paired_views(row)}
                for view in a.VIEWS:
                    v = viewmap[row['id'], view]
                    a.require(v['target'] == row['target'] and v['split_family_id'] == row['split_family_id'], 'Variant metadata')
                    a.require(v['input'] == replay_views[view]['input'], 'Recorded transformation differs from implementation')
                    if view != 'original':
                        a.require(v['surface_changed'] == (v['input'] != row['input']), 'Change flag')
        quota = {'train':187,'validation':31,'test':38,'confirmatory':20}[split]
        a.require(Counter(map(a.cell, source)) == Counter({c:quota for c in a.CELLS}), 'Cell quota')
        counts[split] = {'sources':len(source), 'presentations':len(rows), 'families':len(families[split])}
        print(f'Certified formulas and independently recalculated diagnostics: {split}', flush=True)
    for i, left in enumerate(families):
        for right in list(families)[i+1:]:
            a.require(not families[left] & families[right], 'Family ID overlap')
    save('FORMULA_AUDIT.json', {'splits':counts, 'both_semantic_checks':'passed', 'diagnostics_and_metrics':'recomputed'})


def audit_graphs():
    from src.partition_diverse_qe import build_groups, allocate, partition_rows, features, registry_rows
    from src.balance_diverse_qe import rank
    old_roots = a.read_rows(CONSTRUCTION / 'expanded_step5/examples.jsonl')
    old_states = a.read_rows(CONSTRUCTION / 'expanded_step5/states.jsonl') + a.read_rows(CONSTRUCTION / 'balanced_step6/added_states.jsonl')
    selected = a.read_rows(CONSTRUCTION / 'balanced_step6/selected.jsonl')
    graphs = {}
    for name in ('development','confirmatory'):
        folder = CONSTRUCTION / ('partitions_step7' if name == 'development' else 'confirmatory')
        roots = old_roots if name == 'development' else old_roots + a.read_rows(folder / 'roots.jsonl')
        fresh = [] if name == 'development' else a.read_rows(folder / 'states.jsonl')
        states = old_states + fresh
        choice = selected if name == 'development' else fresh
        print(f'Rebuilding complete {name} family graph', flush=True)
        groups, edges, graph = build_groups(roots, states, choice, progress=True)
        equivalent_json(groups, a.read_rows(folder / 'groups.jsonl'))
        equivalent_json(edges, a.read_rows(folder / ('links.jsonl' if name == 'development' else 'edges.jsonl')))
        report = read(folder / 'REPORT.json')
        equivalent_json(graph, report['graph'])
        # Independently check each near edge using sets instead of integer bit masks.
        registry = {r['id']:r for r in registry_rows(roots, states)}
        for edge in edges:
            if edge['kind'] == 'near_structure':
                left, right = [features(registry[edge[k]]['input']) for k in ('left','right')]
                a.require((len(left & right),len(left | right)) == (edge['intersection'],edge['union']), 'Independent edge check')
        if name == 'development':
            allocation = allocate(groups, selected, report['seed'])
            equivalent_json(allocation, report['allocation'])
            rows = partition_rows(selected, groups, allocation)
            equivalent_json(rows, a.read_rows(folder / 'dataset.jsonl'))
            for split in ('train','validation','test'):
                equivalent_json([r for r in rows if r['split'] == split], a.read_rows(folder / f'{split}.jsonl'))
        else:
            old_ids = {r['root_id'] for r in old_roots}
            eligible = [g for g in groups if not set(g['root_ids']) & old_ids]
            owners = {rid:g['id'] for g in eligible for rid in g['selected_ids']}
            by_cell = {c:[r for r in fresh if r['id'] in owners and a.cell(r) == c] for c in a.CELLS}
            used, chosen = set(), []
            for c in sorted(a.CELLS, key=lambda c:(len({owners[r['id']] for r in by_cell[c]}), c)):
                cell_rows = []
                for row in sorted(by_cell[c], key=lambda r:rank(report['selection_seed'],c,r['id'])):
                    family = owners[row['id']]
                    if family not in used:
                        used.add(family)
                        cell_rows.append(dict(row, split='confirmatory', split_family_id=family,
                            partition_status='fresh_confirmatory_before_model_outputs'))
                    if len(cell_rows) == 20:
                        break
                a.require(len(cell_rows) == 20, 'Insufficient families')
                chosen.extend(cell_rows)
            equivalent_json(sorted(chosen,key=lambda r:r['id']), a.read_rows(folder / 'selected.jsonl'))
            a.require(len(used) == 200, 'Final families not unique')
            for row in a.originals(a.read_rows(a.PACKAGE / 'confirmatory.jsonl')):
                original = next(r for r in chosen if r['id'] == row['id'])
                a.require(all(row[k] == v for k,v in original.items()), 'Frozen source differs from graph selection')
        graphs[name] = dict(graph, graph_and_selection_match=True, independent_near_edge_checks=True)
    save('GRAPH_AUDIT.json', graphs)


def equality_swaps(left, right, env=None):
    env = {} if env is None else env
    a.require(type(left) is type(right), 'Renaming changed tree type')
    a.require(len(children(left)) == len(children(right)), 'Renaming changed arity')
    if isinstance(left,Bool):
        a.require(left == right, 'Renaming changed Boolean value')
        return 0
    if isinstance(left,(Exists,ForAll)):
        return equality_swaps(left.body,right.body,dict(env, **{left.variable.name:right.variable.name}))
    if isinstance(left,(Equal,Less)):
        expected = (env.get(left.left.name,left.left.name),env.get(left.right.name,left.right.name))
        actual = (right.left.name,right.right.name)
        if expected == actual:
            return 0
        a.require(isinstance(left,Equal) and actual == expected[::-1], 'Unexpected rename effect')
        return 1
    return sum(equality_swaps(l,r,env) for l,r in zip(children(left),children(right)))
