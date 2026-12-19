# Reading the benchmark and responses

All paths below are relative to the repository root. Each JSONL line is one
JSON object. Training and validation contain only the original presentation.
For development and final evaluation we also rename bound variables
(`bound_rename`) and reorder commutative children (`commute`).

| File in `data/` | Source problems | Input rows | Saved answers |
| --- | ---: | ---: | ---: |
| `train.jsonl` | 1,870 | 1,870 | — |
| `validation.jsonl` | 310 | 310 | 4,340 |
| `test.jsonl` (development) | 380 | 1,140 | 9,120 |
| `confirmatory.jsonl` (final) | 200 | 600 | 4,800 |
| `smoke.jsonl` (compatibility) | 10 | 10 | 40 |

The ten compatibility inputs come from training. Their answers are excluded
from accuracy estimates. Each model contributes one base observation per
validation input and six more observations across three seeds and two epochs.
The development and final sets use the base model and the three runs at the
selected epoch. These four stages of evaluation account for all 18,300 rows in
`data/responses.jsonl`.

## Join keys

1. Choose the split from `stage`. A name beginning with `smoke-` maps to
   `smoke.jsonl`. Otherwise the last part after the hyphen is the split name.
2. Look up `id` within that split. The pair `(stage, id)` identifies a saved response.
3. Match presentations by `source_id`. When a source has no variants, use its
   `id` and treat its `view` as `original`. Use `split_family_id` to group
   related sources for resampling.

The task uses `E` for existential and `A` for universal quantification.
The field `input` contains the quantified formula, and `target` gives one
equivalent quantifier-free formula. The [prompt](../src/diverse_execution_contract.py)
sets the output rules. `prediction` is decoded model text. An answer can be
correct even when it differs from the target string. `metrics.status` distinguishes
`correct`, `semantic_error`, `invalid_format`, `invalid_contract` and `truncated`.

Each response includes `model`, `input_tokens`, `output_tokens`, `raw_token_ids`
(output tokens), `stop_reason` and `raw_sha256`. The latter is a digest of the
original provider record. The provider records themselves are excluded, so that
digest cannot be recomputed from this package. The [file checksums](../SHA256SUMS)
cover the distributed files.

## Follow one final problem

Here is how to find the paired example from the paper with standard Python.
Run the following from the repository root.

```python
import json
from pathlib import Path

def rows(name):
    with Path("data", name + ".jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)

source = "confirm-state-0128"
inputs = {x["id"]: x for x in rows("confirmatory") if x["source_id"] == source}
stages = {"nemotron-2026091801-confirmatory", "qwen-2026091802-confirmatory"}
for answer in rows("responses"):
    if answer["stage"] in stages and answer["id"] in inputs:
        problem = inputs[answer["id"]]
        print(answer["stage"], problem["view"], problem["input"])
        print(problem["target"], answer["prediction"], answer["metrics"]["status"])
```

The common target is `~(x2 < x1)`. On the original presentation Nemotron
answers correctly and Qwen incorrectly for those seeds. Reordering reverses
both outcomes. For an identical-input comparison, use `state-0412` in
`test.jsonl` and compare `original` with `commute` for the same run.

## Construction records

The directories under `data/construction/` preserve the intermediate inputs
needed to check the benchmark. The files here include repeated records from
successive construction steps. Use the top-level split files to count problems.

| Directory | Evidence |
| --- | --- |
| `library_step2/` | Formula proposals and certified library entries |
| `expanded_step5/` | Expanded states and examples |
| `balanced_step6/` | Additional states and balanced selection |
| `partitions_step7/` | Initial partitions, links, groups and report |
| `confirmatory/` | Fresh candidate pool, roots, edges, groups and final selection |

`data/protocol.json` records the experimental settings. `data/training.json`
summarizes six completed runs. Two interrupted Qwen attempts were replaced
under the same seeds. Administrative fields and remote paths are omitted.
