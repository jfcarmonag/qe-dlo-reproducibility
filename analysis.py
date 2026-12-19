"""Family bootstrap and paired estimates from the original analysis."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np
from src.diverse_qe_probe import parse_surface, path_metrics

PACKAGE = Path(__file__).resolve().parent / "data"
OUT = None

def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]

MODELS = ('nemotron', 'qwen')
SEEDS = (2026091801, 2026091802, 2026091803)
VIEWS = ('original', 'bound_rename', 'commute')
CELLS = [(q, a) for q in range(1, 5) for a in range(q)]
BOOTSTRAPS = 20000

def require(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def originals(rows):
    return sorted((r for r in rows if r.get('view', 'original') == 'original'), key=lambda r: r['id'])


def cell(row):
    return row['metrics']['Q'], row['metrics']['A']

class FamilyBootstrap:
    def __init__(self, rows, seed):
        self.rows = rows
        self.families, self.fi = np.unique([r['split_family_id'] for r in rows], return_inverse=True)
        self.ci = np.array([CELLS.index(cell(r)) for r in rows])
        rng = np.random.default_rng(seed)
        self.counts = rng.multinomial(len(self.families), np.repeat(1 / len(self.families), len(self.families)), BOOTSTRAPS).astype(float)

    def agg(self, x):
        x = np.asarray(x, float)
        out = np.zeros((len(self.families),) + x.shape[1:])
        np.add.at(out, self.fi, x)
        return out

    def means(self, x, mask=None, macro=True):
        x = np.asarray(x, float)
        if x.ndim == 1:
            x = x[:, None]
        mask = np.ones(len(x), bool) if mask is None else np.asarray(mask, bool)
        estimates, reps = [], []
        groups = [mask & (self.ci == c) for c in range(len(CELLS))] if macro else [mask]
        for group in groups:
            if not np.any(group):
                continue
            nums = self.counts @ self.agg(x * group[:, None])
            dens = self.counts @ self.agg(group.astype(float))
            estimates.append(x[group].mean(axis=0))
            reps.append(np.divide(nums, dens[:, None], out=np.full_like(nums, np.nan), where=dens[:, None] != 0))
        return np.mean(estimates, axis=0), np.mean(reps, axis=0)


def interval(point, samples):
    finite = np.asarray(samples)[np.isfinite(samples)]
    return {'estimate': float(point), 'ci95': np.quantile(finite, [.025, .975]).tolist(),
            'bootstrap_replicates_used': len(finite)}


def summarize(bs, x, mask=None, macro=True):
    point, reps = bs.means(x, mask=mask, macro=macro)
    return [interval(p, reps[:, j]) for j, p in enumerate(point)]

def analyze_split(split, rows, outcomes):
    src = originals(rows)
    bs = FamilyBootstrap(src, 2026091901 + int(split == 'confirmatory'))
    viewmap = {(r['source_id'], r['view']): r for r in rows}
    tensor = np.array([[[[outcomes[f'{m}-{s}-{split}'][viewmap[r['id'], v]['id']]['metrics']['correct']
                         for v in VIEWS] for s in ('base',) + SEEDS] for m in MODELS] for r in src], float)
    changed = np.array([[viewmap[r['id'], v]['input'] != r['input'] for v in VIEWS[1:]] for r in src])
    result = {'sources': len(src), 'families': len(bs.families), 'models': {}, 'cells': [], 'profiles': [], 'alternation_support': []}
    for mi, model in enumerate(MODELS):
        y = tensor[:, mi]
        base, trained = y[:, 0, 0], y[:, 1:, 0].mean(axis=1)
        p, r = bs.means(np.column_stack([base, trained, trained - base]))
        primary = {k: interval(p[i], r[:, i]) for i, k in enumerate(('base', 'trained', 'gain'))}
        primary['gain']['ci97_5_bonferroni_two_models'] = np.nanquantile(r[:, 2], [.0125, .9875]).tolist()
        primary['trained_seeds'] = {str(s): float(y[:, si+1, 0].mean()) for si, s in enumerate(SEEDS)}
        primary['all_views_sensitivity'] = dict(zip(('base', 'trained', 'gain'), summarize(bs, np.column_stack([
            y[:, 0].mean(axis=1), y[:, 1:].mean(axis=(1, 2)), y[:, 1:].mean(axis=(1, 2))-y[:, 0].mean(axis=1)]))))
        robust = np.all(y.astype(bool), axis=2).astype(float)
        primary['all_three_correct'] = dict(zip(('base', 'trained'), summarize(bs, np.column_stack([robust[:, 0], robust[:, 1:].mean(axis=1)]))))
        instability = {}
        for vi, view in enumerate(VIEWS[1:], 1):
            mask = changed[:, vi-1]
            measures = []
            for si in range(4):
                o, v = y[:, si, 0], y[:, si, vi]
                measures.append(np.column_stack([o*v, o*(1-v), (1-o)*v, (1-o)*(1-v), np.abs(o-v), v-o]))
            z = np.stack(measures, axis=1)
            z = np.stack([z[:, 0], z[:, 1:].mean(axis=1)], axis=1)
            stability = {'changed_sources': int(mask.sum()), 'unchanged_sources': int((~mask).sum()), 'conditions': {}}
            for ci, cond in enumerate(('base', 'trained')):
                pt, rp = bs.means(z[:, ci], mask, macro=False)
                record = {k: interval(pt[j], rp[:, j]) for j, k in enumerate(('both_correct', 'loss', 'gain', 'both_wrong', 'flip', 'net_change'))}
                denominator = pt[0]+pt[1]
                record['loss_given_original_correct'] = interval(pt[1]/denominator,
                    np.divide(rp[:, 1], rp[:, 0]+rp[:, 1], out=np.full(len(rp), np.nan), where=rp[:, 0]+rp[:, 1] != 0))
                stability['conditions'][cond] = record
            stability['trained_minus_base_flip'] = summarize(bs, z[:, 1, 4]-z[:, 0, 4], mask, macro=False)[0]
            stability['trained_seeds'] = {str(seed): dict(zip(('both_correct', 'loss', 'gain', 'both_wrong', 'flip', 'net_change'),
                measures[i+1][mask].mean(axis=0).tolist())) for i, seed in enumerate(SEEDS)}
            stability['unchanged_outcomes'] = {cond: {'pairs': int((~mask).sum()), 'flip_rate': float(np.abs(y[~mask, ss, 0]-y[~mask, ss, vi]).mean()) if (~mask).any() else None}
                for cond, ss in [('base', 0), ('seed1', 1), ('seed2', 2), ('seed3', 3)]}
            instability[view] = stability
        result['models'][model] = {'accuracy': primary, 'rewrites': instability}
        for q, a in CELLS:
            mask = np.array([cell(row) == (q, a) for row in src])
            vals = summarize(bs, np.column_stack([base, trained, trained-base]), mask, macro=False)
            result['cells'].append({'model': model, 'Q': q, 'A': a, 'n': int(mask.sum()),
                'families': len(set(np.array([r['split_family_id'] for r in src])[mask])),
                **dict(zip(('base', 'trained', 'gain'), vals)), 'trained_seeds': y[mask, 1:, 0].mean(axis=0).tolist()})
        for name, getter in (
            ('Q', lambda r: r['metrics']['Q']), ('C', lambda r: r['metrics']['C']),
            ('V', lambda r: r['metrics']['V']), ('implication_count', lambda r: r['metrics']['connectives']['implies']),
            ('implication_density', lambda r: r['metrics']['D_implies']), ('implication_depth', lambda r: r['metrics']['R_implies']),
            ('boolean_depth', lambda r: r['metrics']['B']), ('bound_interaction', lambda r: r['metrics']['I']),
            ('quantifier_depth', lambda r: r['metrics']['R']), ('F', lambda r: r['metrics']['F']),
            ('copyable_target', lambda r: int(r['diagnostics']['copyable_qf_subformula'])),
            ('all_blocks_constant', lambda r: int(r['diagnostics']['all_quantified_blocks_constant'])),
            ('every_flip_matters', lambda r: int(r['diagnostics']['also_every_quantifier_flip_changes_meaning'])),
        ):
            values = np.array([getter(r) for r in src])
            # Exact profiles, avoiding post-hoc cut points and subgroup hypothesis tests.
            for value in sorted(set(values)):
                mask = values == value
                result['profiles'].append({'model': model, 'metric': name, 'value': float(value), 'n': int(mask.sum()),
                    'base': float(base[mask].mean()), 'trained': float(trained[mask].mean()), 'gain': float((trained-base)[mask].mean())})
    # Pairwise model difference is secondary, not another primary hypothesis.
    result['qwen_minus_nemotron_trained'] = summarize(bs, tensor[:, 1, 1:, 0].mean(axis=1)-tensor[:, 0, 1:, 0].mean(axis=1))[0]
    # Descriptive support for A=0 versus A=Q-1, within fixed Q and coarse N,F,T strata.
    # Bins are post-collection implementation choices; report dropped support explicitly.
    for q in (2, 3, 4):
        by_stratum = defaultdict(lambda: defaultdict(list))
        raw = {a: [] for a in (0, q-1)}
        for i, row in enumerate(src):
            a = row['metrics']['A']
            if row['metrics']['Q'] != q or a not in raw:
                continue
            n, f = row['metrics']['N'], row['metrics']['F']
            t = path_metrics(parse_surface(row['target']))['N']
            key = ((n-1)//5, f, (t-1)//3)
            by_stratum[key][a].append(i)
            raw[a].append(i)
        supported = [s for s in by_stratum.values() if all(s[a] for a in raw)]
        record = {'Q': q, 'comparison': f'A={q-1} minus A=0', 'N_bin_width': 5, 'F': 'exact', 'target_nodes_bin_width': 3,
                  'source_counts_before': {str(a): len(ids) for a, ids in raw.items()},
                  'source_counts_on_common_support': {str(a): sum(len(s[a]) for s in supported) for a in raw},
                  'supported_strata': len(supported), 'models': {}}
        for mi, model in enumerate(MODELS):
            values = tensor[:, mi, 1:, 0].mean(axis=1)
            contrasts = [float(values[s[q-1]].mean()-values[s[0]].mean()) for s in supported]
            weights = [min(len(s[0]), len(s[q-1])) for s in supported]
            record['models'][model] = {'raw_difference': float(values[raw[q-1]].mean()-values[raw[0]].mean()),
                'common_support_difference': float(np.average(contrasts, weights=weights)) if supported else None}
        result['alternation_support'].append(record)
    # Standalone source-level evidence for reuse; one base observation, three SFT seeds.
    with (OUT / f'SOURCES_{split}.jsonl').open('w') as handle:
        for i, row in enumerate(src):
            record = {k: row[k] for k in ('id', 'split_family_id', 'input', 'target', 'metrics', 'diagnostics', 'target_semantic_key')}
            record['target_nodes'] = path_metrics(parse_surface(row['target']))['N']
            record['outcomes'] = {m: {str(s): {v: int(tensor[i, mi, si, vi]) for vi, v in enumerate(VIEWS)}
                                     for si, s in enumerate(('base',) + SEEDS)} for mi, m in enumerate(MODELS)}
            handle.write(json.dumps(record, sort_keys=True) + '\n')
    return result
