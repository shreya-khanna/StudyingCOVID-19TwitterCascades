# Linguistic Drift, Toxicity, and Engagement in COVID-19 Misinformation Cascades

An empirical social computing study analyzing how fact-checked COVID-19 claims evolve structurally and linguistically as they propagate on Twitter—and how semantic drift, overt toxicity, and emotion shape audience engagement.

---

## Research Questions

- **RQ1 (Depth & Framing):** Do linguistic drift and hostility escalate with cascade depth, and does this differ between false and true claims?
- **RQ2 (Cascade Structure):** What structural shapes do COVID-19 claim cascades exhibit (isolated, star-like broadcast, chain-like, branching), do false claims differ topologically from true claims, and how does structure relate to origin user influence?
- **RQ3 (Engagement):** Do semantic drift, toxicity, and positive/negative emotion predict engagement (likes and retweets) differently in false versus true claims?

---

## Key Findings

1. **Drift Without Escalation (RQ1):** Posts drift semantically further from the depth-0 origin tweet at deeper hops (claim-level Wilcoxon $p = 0.0002$ across 26 claims reaching depth $\ge 4$), whereas toxicity ($p = 0.470$) and negative emotion ($p = 0.226$) do not escalate with depth. Apparent escalation in naive post-level tests disappears once posts are clustered within claims.
2. **Cascade Structure & Origin Influence (RQ2):** Across all 184 COVID-19 claims, `43.5%` are Branching (`n=80`), `38.0%` are Star-Like (`n=70`), and `18.5%` are Isolated (`n=34`), with no conventionally significant true-vs.-false topological separation ($p \ge 0.059$). However, Branching cascades originate from significantly larger accounts than Star-Like broadcasts (`718K` vs. `184K` median origin followers, $p = 0.042$) and exhibit higher mean toxicity (`0.143` vs. `0.048`, $p = 0.017$).
3. **The Audience Engagement Filter (RQ3):** Controlling for follower count, following-to-follower ratio, account age, hours since origin, depth, and Claim Fixed Effects ($N = 5,956$ pairs across 130 claims):
   - **Semantic drift** penalizes engagement probability, more steeply in false-claim cascades ($p = 0.0055$ likes, $p = 0.0093$ retweets).
   - **Negative emotion** selectively boosts like volume in false-claim cascades ($\beta = +0.218, p = 0.0048$), whereas **positive emotion** shows no fake-claim amplification ($p = 0.658$).
   - **Overt toxicity** suppresses retweet volume among engaged posts ($\beta = -0.080, p = 0.00069$).
4. **External API Validation:** `unitary/toxic-bert` strongly correlates with the Google Perspective API across a stratified subset ($N = 298$, Pearson $r = 0.838$ for toxicity, $r = 0.873$ for profanity), and Perspective `TOXICITY` replicates the null depth result ($p = 0.901$).

---

## Dataset Summary ([FibVID](https://zenodo.org/record/4441391))

| Stage | Count |
|---|---|
| Catalogued claims (`news_claim.csv`) | 1,353 |
| Claims with propagation data (`claim_propagation.csv`) | 295 (221,253 rows) |
| COVID-19 claims (`group in {0, 1}`) | 184 (141 Fake, 43 True; 159,502 non-origin posts) |
| Valid parent–child pairs | 154,741 |
| Stratified working sample (`data/offline_intensity_sample.csv`) | 6,009 pairs across 130 claims |
| Controlled engagement sample (with user & timing metadata) | 5,956 pairs across 130 claims |
| Google Perspective API validation subset | 298 unique tweets |

---

## Repository Structure

```text
SocComp/
├── README.md                    # Project overview and usage guide
├── CODEBASE_STRUCTURE.md        # Detailed technical map of active vs. legacy files
├── data/
│   ├── claim_propagation/       # FibVID propagation & origin tweet tables
│   ├── news_claim/              # Fact-checked claim labels & text
│   ├── user_information/        # Pseudonymized user metadata
│   ├── cache/                   # Cached MiniLM, Toxic-BERT, and VADER outputs
│   └── *.csv, *.jsonl           # Processed analysis outputs & Perspective validation
├── diagrams/                    # draw.io flowcharts & conceptual framework diagrams
├── figures/
│   ├── linguistic_intensity/    # RQ1 figures
│   ├── cascade_structure/       # RQ2 figures
│   └── engagement/              # RQ3 figures
├── notebooks/                   # Exploratory & toxicity analysis notebooks
├── scripts/
│   ├── analysis/                # Core scoring, statistical, and plotting scripts
│   └── visualization/           # Cascade tree & supplementary plotting scripts
└── archive/                     # Legacy pilot scripts, docs, and superseded figures
```

---

## Reproducing the Pipeline

Run commands from the repository root using the project virtual environment:

```powershell
# 1. Data quality and join-integrity audit
.\.venv\Scripts\python.exe scripts\analysis\data_quality_check.py

# 2. End-to-end NLP scoring, cascade metrics, and RQ1/RQ2 base figures
.\.venv\Scripts\python.exe scripts\analysis\run_comprehensive_analysis.py

# 3. Engagement models, origin-to-child drift, and Claim Fixed Effects tables
.\.venv\Scripts\python.exe scripts\analysis\engagement_association_analysis.py
.\.venv\Scripts\python.exe scripts\analysis\paper_upgrade_checks.py
.\.venv\Scripts\python.exe scripts\analysis\paper_final_tables.py

# 4. Structure frequencies, origin influence, +ve/-ve emotion & linear plots
.\.venv\Scripts\python.exe scripts\analysis\feedback_analyses.py

# 5. Google Perspective API validation (requires PERSPECTIVE_API_KEY in .env; 60 RPM)
.\.venv\Scripts\python.exe scripts\analysis\run_perspective_validation.py --limit 300
```

> **Note:** Never commit or upload `.env` (API keys) or `.venv/` when sharing the repository or Google Drive submission folder.
