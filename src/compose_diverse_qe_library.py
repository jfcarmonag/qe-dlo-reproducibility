"""Step 3: local random composition walks over a frozen equivalence library.

Record states at Q=1..4 with fixed QF targets. No quality-based selection, model
calls, training, new library entries, or changes to historical artifacts.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import time

from src.dlo_core import Exists, ForAll, free_variables, render
from src.diverse_qe_probe import (
    WorkLimit, all_names, certify, occurrences, parse_surface, path_metrics,
    profile, replace_at, shape_id, signature,
)
from src.diverse_qe_library import EquivalenceLibrary, diagnostics

VERSION = "diverse-qe-composition-0.1"


def checked_payload(folder, name):
    report = json.loads((folder / "REPORT.json").read_text())
    payload = (folder / name).read_bytes()
    if hashlib.sha256(payload).hexdigest() != report["sha256"][name]:
        raise ValueError(f"Input changed: {folder / name}")
    return [json.loads(line) for line in payload.decode().splitlines()]


def state_diagnostics(formula, target):
    names = sorted(v.name for v in free_variables(formula) | free_variables(target))
    bits = signature(target, names)
    result = diagnostics(formula, names, bits)
    blocks = []
    for path, part in occurrences(formula):
        if isinstance(part, (Exists, ForAll)):
            try:
                constant = len(set(signature(part))) == 1
            except WorkLimit:
                constant = None
            blocks.append({"path": path, "constant": constant})
    result.update(quantified_blocks=blocks,
                  all_quantified_blocks_constant=bool(blocks) and all(b["constant"] is True for b in blocks),
                  some_quantified_block_constant=any(b["constant"] is True for b in blocks),
                  block_diagnostics_unresolved=sum(b["constant"] is None for b in blocks))
    return result
