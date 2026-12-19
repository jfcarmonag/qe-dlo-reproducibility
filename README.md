# Fine-Tuning Language Models for Quantifier Elimination: Accuracy and Instability

**Juan Felipe Carmona · Jorge Cely · Yiby Karolina Morales**

Can a fine-tuned language model eliminate quantifiers from a formula, and does
its answer stay correct when the same problem is written differently? The
`qe-dlo-reproducibility` repository contains the benchmark, 18,300
recorded responses and the code used to evaluate Qwen and Nemotron on dense
linear orders without endpoints.

[Data guide](docs/data.md) · [Verification guide](docs/verification.md) ·
[Licenses](LICENSE.md) · [Citation](CITATION.cff)

## Reproduce the results

Use Python 3.12. Run the commands below from the repository root on macOS
or Linux. The output directory (`audit` below) must not already exist.
The full check takes several minutes. Once the two dependencies are installed,
it runs offline on a CPU. No account, model weights or API key are needed.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B check_all.py audit --full
```

A successful run ends with `PASS including exploratory checks and full verification`.
Open `audit/original/tables/primary.tex` for Table 2 and
`audit/original/figure.csv` for the counts and percentages in Figure 1.
The script checks all twelve tables against the manuscript's SHA-256 digests
and the figure data against [the reference CSV](reference/figure.csv).

For an independent check using only the Python standard library, run
`python3.12 -B check.py checks`. It grades every saved answer, checks the
selected epochs and verifies the input formulas against their targets.
See [the reproduction guide](docs/verification.md) for the individual
checks, statistical definitions and a map from paper tables to output files.

## What to expect

On the 200 original formulas from held-out families, each model has one base
evaluation and three fine-tuning runs. The table reports accuracy in percent
and paired gains in percentage points. Intervals resample source families
and condition on the recorded runs.

| Model | Base | Fine-tuned | Gain | 95% interval for gain |
| --- | ---: | ---: | ---: | ---: |
| Nemotron | 24.50 | 57.67 | +33.17 | [26.23, 40.10] |
| Qwen | 24.00 | 59.83 | +35.83 | [29.21, 42.33] |

After reordering conjunctions and disjunctions, each model gave 13 fewer
correct answers across 600 paired evaluations. Correctness changed in 201 pairs for
Nemotron and 161 for Qwen. Some repeated identical inputs also produced
different results, so the paired changes cannot all be attributed to reordering.

## Inspect the evidence

- [Data guide and worked example](docs/data.md) explains how to join an input,
  its equivalent presentations and each model's recorded answers.
- [Experimental protocol](data/protocol.json) and [completed runs](data/training.json)
  give the model identifiers, seeds, hyperparameters and epoch selection.
- [Prompt and scoring contract](src/diverse_execution_contract.py) defines
  the syntax and semantic checks. [Independent evaluator](semantics.py)
  implements a separate parser and order-type calculation.
- [Citation metadata](CITATION.cff) identifies this software and dataset.

The analysis starts from saved responses. It does not rerun training or
inference, reconstruct tokenization or require access to remote checkpoints.
The package excludes model weights, tokenizer files and service logs.

## Model responses and provenance

The [response file](data/responses.jsonl) contains model-generated answers.
We sampled both base and fine-tuned models through the
[Tinker SDK](https://thinkingmachines.ai/tinker/) (Thinking Machines Lab, 2026),
version 0.29.0. The authors' scoring code evaluated those answers.

| Model | Validation | Development | Final | Compatibility | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | 2,170 | 4,560 | 2,400 | 20 | 9,150 |
| [NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) | 2,170 | 4,560 | 2,400 | 20 | 9,150 |

The file preserves repeated answers, invalid outputs and six truncated
Nemotron responses. Compatibility checks are excluded from accuracy estimates.

## Licensing and citation

The code is available under the [MIT license](LICENSES/MIT.txt).
The dataset and documentation are available under
[CC BY 4.0](LICENSES/CC-BY-4.0.txt) to the extent that the licensors hold
the relevant copyright and database rights, including rights in the
selection, arrangement and annotations where protected. We claim no exclusive
rights in individual mathematical formulas or unprotected model outputs.

See [license scope and attribution](LICENSE.md) for the terms that apply
to each part of the repository. Please use [CITATION.cff](CITATION.cff)
to cite the dataset and analysis code, and cite the accompanying paper
when discussing its findings.
