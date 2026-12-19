# Offline verification

Run commands from the repository root with Python 3.12. Choose a new output
path for each run. Leave assertions enabled. The `-O` and `-OO` flags disable
essential checks. Use the two versions in [requirements.txt](../requirements.txt)
for the analysis and full verification.

| Command | Scope |
| --- | --- |
| `python -B check.py checks` | Independent parsing and grading, selected epochs, input equivalence and substitution baselines. Standard library only. |
| `python -B reproduce.py --output results` | Also calculate estimates and intervals, rebuild the tables and figure data, check file hashes and summarize the library. |
| `python -B check_all.py audit` | Also run the quantifier, paired-response and split analyses from the saved data. |
| `python -B check_all.py audit --full` | Additionally rerun the original scorer, certify formulas, rebuild the family graphs and check all 1,960 final quantifier assignments with Z3. |

A verifier timeout stops the full check. It does not count as an incorrect
mathematical answer. Each of the twelve tables must match its recorded
SHA-256 digest exactly. The figure check compares the numbers used for the
plot. Typesetting the paper is outside the scope of this repository.

## Find the results

Paths below assume the full command above. When running `reproduce.py` alone,
replace `audit/original/` with your chosen output path.

| Manuscript | Output under `audit/original/tables/` |
| --- | --- |
| 1 · Split composition | `composition.tex` |
| 2 · Primary accuracy | `primary.tex` |
| 3 · Subgroups | `subgroups.tex` |
| 4 · Stricter subset | `stricter.tex` |
| 5 · Changes in correctness | `transitions.tex` |
| D.6 · Individual seeds | `seeds.tex` |
| D.7 · Output categories | `quality.tex` |
| D.8 · Reliability | `reliability.tex` |
| E.9 · Quantifier and alternation cells | `cells.tex` |
| F.10 · Connective count | `connectives_C.tex` |
| F.11 · Connective variety | `connectives_V.tex` |
| F.12 · Implication count | `connectives_implication_count.tex` |

For Figure 1, `audit/original/figure.csv` counts source–run triples with zero,
one or two, and three correct answers across the three presentations.

## Estimates and uncertainty

- `audit/original/estimates.json` contains the primary comparisons. The bootstrap
  resamples families, then averages ten cell means with equal weight. Seeds are
  2026091902 for the final set and 2026091901 for development. The paired
  presentation analyses average eligible source formulas. All intervals
  condition on the observed model runs.
- `audit/original/breakdowns.json` reports subgroup estimates, output categories,
  paired counts and identical-input controls. Subgroup bootstrap seeds are
  2026091942 (final) and 2026091941 (development).
- `audit/original/substitution.csv` gives the exploratory baseline for each source.
  `first` replaces every bound occurrence with the lowest-index free variable.
  `named` restricts quantifiers to values of the free variables. In
  `substitution.json` the first rule succeeds on 147 of 200 final problems.
- `audit/paired.json`, `audit/outcomes.csv` and `audit/subgroups.csv` contain secondary
  comparisons. Tuned accuracy averages the three runs for each source before
  pairing with the single base observation. Values are fractions. Even the
  `all` subgroup uses an eligible-source mean. Use `estimates.json` for the
  paper's primary interval. The additional within-cell bootstrap uses seed
  418226. Semantic differences require two complete, valid answers.

## Semantic and split checks

The original evaluator uses rational representatives of weak order types.
[The independent evaluator](../semantics.py) uses a separate parser and
integer representatives with space for all remaining quantified variables.
Both consider ties between free variables.

[The quantifier audit](../quantifier_audit.py) considers every subset of
flipped quantifiers for each original formula. Mask zero leaves the input
unchanged. In the full run Z3 independently checks equivalence to the target
for every assignment on the final set. This part shares a parser between
the two evaluators. No new responses are generated.

- `audit/sensitivity.csv` has one row per original. Read `flip_mask` as text
  to preserve leading zeroes. It marks individual flips in preorder.
  `n_meanings` counts distinct truth tables across all assignments. A count
  above one marks a sensitive formula. `old_missing` counts unresolved single
  flips in the historical diagnostics on three training or validation rows.
  Recalculation resolves them without altering the saved scores. The effective
  key removes variables that cannot affect the truth function.
- `audit/original/GRAPH_AUDIT.json` and `audit/original/FORMULA_AUDIT.json` report
  the full graph and formula checks. [Partition code](../src/partition_diverse_qe.py)
  defines canonical features and connected components.
- `audit/joint_graph.csv` lists the four mixed components in the enlarged graph.
  `audit/split.json` reports composition, overlap, epoch selection after
  exclusion and constant answers. All 200 final sources remain eligible.

The exploratory analyses did not determine epoch selection. See the
[data guide](data.md) for the input files and an example from the final set.
