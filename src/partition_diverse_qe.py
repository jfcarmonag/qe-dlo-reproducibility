"""Developmental structural-family splits; equal answers may cross partitions.

Groups join common roots, identical canonical structures, and Jaccard >= .9
neighbours using canonical subtree features at heights 1..3. Graph construction
uses the full main reservoir and its roots, including unselected bridging rows.
No thresholds are tuned using model outputs. Input formulas are never edited.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

from src.dlo_families import structural_template
from src.diverse_qe_probe import flatten_ac, parse_surface, shape_id
from src.balance_diverse_qe import CELLS, cell, describe, rank

VERSION = "diverse-qe-structural-partitions-0.1"
SPLITS = ("train", "validation", "test")
RATIOS = (30, 5, 6)  # Original central plan: 6000 : 1000 : 1200.


class DisjointSet:
    def __init__(self, values):
        self.parent = {v: v for v in values}

    def find(self, value):
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def features(text):
    """Sets of truncated canonical subtrees, not tokens or generator labels.

Canonicalize the whole AC-normalized tree first (free renaming, bound de Bruijn
indices), then collect every subtree truncated at each of heights 1,2,3. Include
the height tag; at a cut boundary retain a marker instead of descendants. Atom
features retain comparison direction and free/bound variable identities.
"""
    tree = json.loads(structural_template(flatten_ac(parse_surface(text))))
    result = set()

    def truncate(node, height):
        if height == 0:
            return ["cut"]
        return [truncate(x, height - 1) if isinstance(x, list) else x for x in node]

    def visit(node):
        for height in (1, 2, 3):
            result.add(json.dumps([height, truncate(node, height)], separators=(",", ":")))
        for child in node:
            if isinstance(child, list):
                visit(child)

    visit(tree)
    return frozenset(result)


def registry_rows(roots, reservoir):
    rows = [{"id": f'root:{r["root_id"]}', "root_id": r["root_id"],
             "input": r["target"], "structure_id": r["root_id"]} for r in roots]
    rows += [{k: r[k] for k in ("id", "root_id", "input", "structure_id")} for r in reservoir]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Registry IDs collide")
    return rows


def build_groups(roots, reservoir, selected, progress=False):
    registry = registry_rows(roots, reservoir)
    root_ids = {r["root_id"] for r in roots}
    if not {r["root_id"] for r in registry} <= root_ids:
        raise ValueError("Unknown root in reservoir")
    dsu = DisjointSet(root_ids)
    cached = {}
    feature_sets = []
    for i, row in enumerate(registry):
        if row["structure_id"] not in cached:
            cached[row["structure_id"]] = features(row["input"])
        feature_sets.append(cached[row["structure_id"]])
        if progress and (i + 1) % 2000 == 0:
            print(f"Canonical features: {i+1}/{len(registry)}", flush=True)
    vocabulary = {f: i for i, f in enumerate(sorted(set().union(*feature_sets)))}
    masks = [sum(1 << vocabulary[f] for f in fs) for fs in feature_sets]
    sizes = [len(fs) for fs in feature_sets]
    edges = []
    owners = {}
    for row in registry:
        previous = owners.get(row["structure_id"])
        if previous is not None and previous["root_id"] != row["root_id"]:
            dsu.join(previous["root_id"], row["root_id"])
            edges.append({"left": previous["id"], "right": row["id"], "kind": "exact_structure"})
        owners.setdefault(row["structure_id"], row)
    compared = 0
    for i, left in enumerate(registry):
        for j in range(i + 1, len(registry)):
            right = registry[j]
            if left["root_id"] == right["root_id"]:
                continue
            # Upper bound on Jaccard: min(size)/max(size). Exact integer comparison.
            if 10 * min(sizes[i], sizes[j]) < 9 * max(sizes[i], sizes[j]):
                continue
            compared += 1
            intersection = (masks[i] & masks[j]).bit_count()
            union = sizes[i] + sizes[j] - intersection
            if 10 * intersection >= 9 * union:
                dsu.join(left["root_id"], right["root_id"])
                edges.append({"left": left["id"], "right": right["id"], "kind": "near_structure",
                              "intersection": intersection, "union": union})
        if progress and (i + 1) % 2000 == 0:
            print(f"Family graph: {i+1}/{len(registry)} rows; {len(edges)} links", flush=True)
    components = defaultdict(list)
    for root_id in sorted(root_ids):
        components[dsu.find(root_id)].append(root_id)
    selected_by_root = defaultdict(list)
    for row in selected:
        selected_by_root[row["root_id"]].append(row)
    groups = []
    for ids in sorted(components.values()):
        rows = sorted([r for identity in ids for r in selected_by_root[identity]], key=lambda r: r["id"])
        identity = "split-family-" + hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:24]
        counts = Counter(cell(r) for r in rows)
        groups.append({"id": identity, "root_ids": ids, "selected_ids": [r["id"] for r in rows],
                       "size": len(rows), "cell_counts": [counts[c] for c in CELLS]})
    graph = {"registry_rows": len(registry), "root_count": len(root_ids),
             "feature_vocabulary": len(vocabulary), "size_eligible_cross_root_pairs": compared,
             "edge_counts": dict(sorted(Counter(e["kind"] for e in edges).items())),
             "all_components": len(groups), "selected_components": sum(g["size"] > 0 for g in groups),
             "largest_selected_component": max((g["size"] for g in groups), default=0),
             "jaccard_threshold": "9/10", "feature_heights": [1, 2, 3]}
    return groups, edges, graph


def targets_for(selected):
    counts = Counter(cell(r) for r in selected)
    targets = [[0] * len(CELLS) for _ in SPLITS]
    denominator = sum(RATIOS)
    for j, c in enumerate(CELLS):
        n = counts[c]
        integers = [n * ratio // denominator for ratio in RATIOS]
        order = sorted(range(len(SPLITS)), key=lambda i: (-(n * RATIOS[i] % denominator), i))
        for i in order[:n - sum(integers)]:
            integers[i] += 1
        for i, value in enumerate(integers):
            targets[i][j] = value
    return targets


def assignment_score(counts, targets):
    return sum((counts[s][j] - targets[s][j]) ** 2 / max(1, targets[s][j])
               for s in range(3) for j in range(len(CELLS)))


def allocate(groups, selected, seed=2026091801):
    active = [g for g in groups if g["size"]]
    targets = targets_for(selected)
    best = None
    for restart in range(8):
        ordered = sorted(active, key=lambda g: (-g["size"], rank(seed, restart, g["id"])))
        counts = [[0] * len(CELLS) for _ in SPLITS]
        assigned = {}

        def delta_move(vec, src, dst):
            total = 0.0
            for j, v in enumerate(vec):
                if not v:
                    continue
                if src is not None:
                    old = counts[src][j] - targets[src][j]
                    total += ((old - v) ** 2 - old ** 2) / max(1, targets[src][j])
                old = counts[dst][j] - targets[dst][j]
                total += ((old + v) ** 2 - old ** 2) / max(1, targets[dst][j])
            return total

        def move(g, src, dst):
            for j, v in enumerate(g["cell_counts"]):
                if src is not None:
                    counts[src][j] -= v
                counts[dst][j] += v
            assigned[g["id"]] = dst

        for group in ordered:
            dst = min(range(3), key=lambda s: (delta_move(group["cell_counts"], None, s), s))
            move(group, None, dst)
        # Deterministic whole-family coordinate descent, then whole-family swaps.
        for _ in range(20):
            changed = False
            for group in ordered:
                src = assigned[group["id"]]
                dst = min(range(3), key=lambda s: 0 if s == src else delta_move(group["cell_counts"], src, s))
                if dst != src and delta_move(group["cell_counts"], src, dst) < -1e-10:
                    move(group, src, dst)
                    changed = True
            for i, left in enumerate(ordered):
                for right in ordered[i + 1:]:
                    a, b = assigned[left["id"]], assigned[right["id"]]
                    if a == b:
                        continue
                    vec = [x - y for x, y in zip(left["cell_counts"], right["cell_counts"])]
                    if delta_move(vec, a, b) < -1e-10:
                        move(left, a, b)
                        move(right, b, a)
                        changed = True
            if not changed:
                break
        score = assignment_score(counts, targets)
        candidate = {"score": score, "counts": counts, "targets": targets,
                     "assignment": {k: SPLITS[v] for k, v in sorted(assigned.items())}, "restart": restart}
        if best is None or score < best["score"] - 1e-10:
            best = candidate
    return best


def partition_rows(selected, groups, allocation):
    owners = {identity: group["id"] for group in groups for identity in group["selected_ids"]}
    if set(owners) != {r["id"] for r in selected}:
        raise ValueError("Groups do not cover selected rows exactly")
    return [dict(row, split=allocation["assignment"][owners[row["id"]]], split_family_id=owners[row["id"]],
                 partition_status="development_only_not_confirmatory") for row in selected]
