# SocComp Codebase Structure

This repository studies how fact-checked COVID claims diffuse through the FibVID dataset. The active workflow combines cascade structure, linguistic change, toxicity/emotion scores, and engagement.

## Start here

The current analysis path is:

1. `data/claim_propagation/claim_propagation.csv` is the main propagation table.
2. `scripts/analysis/run_comprehensive_analysis.py` builds parent-child pairs, scores text, computes linguistic measures, produces the current scored sample, and generates the main figures.
3. `scripts/analysis/engagement_association_analysis.py` models likes and retweets using the scored sample.
4. `scripts/analysis/analysis_claim_level.py`, `analysis_mixed_effects.py`, and `analysis_post_types.py` provide follow-up robustness and interpretation checks.
5. Results are written to `data/` and figures to `figures/`.

Run commands from the repository root using the project virtual environment. The scripts now locate the repository root from their own locations, so they can also be invoked by path from another working directory.

```powershell
.\.venv\Scripts\python.exe scripts\analysis\data_quality_check.py
.\.venv\Scripts\python.exe scripts\analysis\run_comprehensive_analysis.py
.\.venv\Scripts\python.exe scripts\analysis\engagement_association_analysis.py
```

The comprehensive pipeline performs model inference and may require the locally cached Hugging Face models and NLTK VADER resource. It can regenerate the checked-in processed CSVs and figures.

## Directory map

```text
SocComp/
├── CODEBASE_STRUCTURE.md       # This guide
├── .env                        # Local credentials; never commit or share
├── data/
│   ├── claim_propagation/      # Main FibVID propagation and origin tables
│   ├── news_claim/             # Fact-checked claim metadata
│   ├── user_information/       # Pseudonymised user metadata
│   ├── network_model/          # FibVID-provided network-model example
│   └── *.csv                   # Checked-in processed results
├── figures/                    # Generated figures grouped by purpose
├── scripts/
│   ├── analysis/               # Active analysis and statistical scripts
│   └── visualization/          # Active exploratory/figure scripts
├── notebooks/                  # Current notebook-based analysis
└── archive/
    ├── legacy_scripts/         # Earlier pilot, API, and superseded pipelines
    ├── legacy_notebooks/       # Earlier exploratory notebook
    └── legacy_docs/            # Historical audits and follow-up reports
```

## Active scripts

### `scripts/analysis/`

- `run_comprehensive_analysis.py`: authoritative end-to-end scoring and cascade-shape workflow. It writes `data/offline_intensity_sample.csv`, `data/cascade_shape_metrics.csv`, and the current main figures.
- `engagement_association_analysis.py`: claim-clustered logistic and OLS models for any engagement, positive engagement volume, and all-post log volume. It writes `data/engagement_association_results.csv`.
- `paper_upgrade_checks.py`: controlled RQ3 models with user/timing controls and origin-to-child divergence checks.
- `paper_final_tables.py`: Claim Fixed Effects RQ3 tables and RQ2 Mann-Whitney summary (`data/rq3_claim_fe_results.csv`, `data/rq2_cascade_summary.csv`).
- `feedback_analyses.py`: 4-class cascade structure classification, origin influence, positive/negative emotion models, and publication figures.
- `reviewer_fix_checks.py` & `generate_full_rq3_table.py`: text-length-controlled simple slopes with BH-FDR corrections (`data/rq3_full_appendix_table.csv`), ancestor-traced divergence, and size-controlled toxicity checks.
- `run_perspective_validation.py`: Google Perspective API external validation (`data/perspective_scores.jsonl`, `data/perspective_validation_correlations.csv`).
- `analysis_claim_level.py`: paired claim-level shallow-versus-deep Wilcoxon tests with bootstrap intervals.
- `analysis_mixed_effects.py`: mixed-effects attempt plus claim-clustered OLS fallback for depth effects.
- `analysis_post_types.py`: heuristic post-type sensitivity analysis. The raw dataset has no explicit edge-type column.
- `data_quality_check.py`: schema, missingness, row-count, and join-integrity checks for the four FibVID tables.
- `task4_stats.py`: compact descriptive/statistical summaries used during the earlier audit.

### `scripts/visualization/`

These scripts generate focused engagement and cascade-tree views. The comprehensive pipeline remains the source of the current seven-figure analysis set. The visualization scripts are useful for inspection and presentation variants, but are not separate inferential pipelines.

## Data products

- `data/offline_intensity_sample.csv`: current 6,009-pair scored sample used by the main follow-up analyses.
- `data/cascade_shape_metrics.csv`: one row per COVID claim with size, maximum depth, breadth, star ratio, and structural virality.
- `data/cascade_structure_types.csv`: structure-type classification (`Isolated`, `Star-Like`, `Narrow Multi-Hop`, `Branching`) with origin user metadata.
- `data/engagement_association_results.csv`: baseline clustered engagement model coefficients.
- `data/rq3_claim_fe_results.csv` & `data/rq3_full_appendix_table.csv`: Claim Fixed Effects and BH-FDR corrected simple-slope results.

## Current figures

See `figures/README.md`. The main current figures are grouped into:

- `figures/linguistic_intensity/`
- `figures/engagement/`
- `figures/cascade_structure/`

Legacy pilot figures are archived under `archive/legacy_figures/pilot/`.

## Archive policy

The archive contains material that is useful for provenance but should not be treated as the current analysis:

- `archive/legacy_scripts/` contains the earlier Moder8r/Perspective/API workflows and the superseded offline pipeline.
- `archive/legacy_notebooks/` contains the first exploratory notebook.
- `archive/legacy_docs/` contains the detailed historical audit and follow-up results that explain how the current workflow evolved.

Nothing in the archive is required for the current RQ results. It is kept so that older figures and methodological decisions remain traceable.

## Research-question mapping

| Question | Main evidence | Current status |
|---|---|---|
| RQ1: linguistic/hostility change with depth | `offline_intensity_sample.csv`, claim-level tests, ancestor-traced checks | Ancestor semantic divergence rises with depth ($p < 0.001$); toxicity and negative sentiment do not escalate |
| RQ2: true versus false cascade structure | `cascade_shape_metrics.csv`, `cascade_structure_types.csv` | No significant true-vs-false topological separation; higher unadjusted branching toxicity reflects cascade size |
| RQ3: linguistic features and engagement | `rq3_full_appendix_table.csv` | Overt toxicity suppresses retweet volume in engaged fake-claim posts ($p_{\text{FDR}} = 0.016$); divergence & negative sentiment show exploratory veracity-dependent patterns |

## Important interpretation constraints

1. FibVID does not provide an explicit retweet, quote-tweet, or reply type in the propagation table.
2. `depth` and `parent_id` are supplied dataset fields; the project reconstructs links but does not independently validate the original collection process.
3. The older absolute toxicity-difference composite treats escalation and de-escalation as the same kind of change.
4. The engagement sample is stratified across claims/depths and is not automatically population-weighted.
5. Engagement is highly skewed and age-adjusted models should be preferred for the next analysis iteration.

