# When Booklet Randomization Isn't Neutral: Differential Fatigue, Difficulty Ordering, and 3PL IRT Score Penalties in Brazil's ENEM (2018-2023)

Replication package and empirical pipeline for the study analyzing item position effects, differential cognitive fatigue across item difficulty and examinee ability, and 3PL Item Response Theory (IRT) coherence penalties across **17,166,930 complete exam takers** in six consecutive editions of Brazil's National High School Exam (ENEM, 2018 to 2023).

## Key Empirical Findings

1. **Stable Pure Position Decay (Two-Way FE: Item FE + Booklet Color FE, clustered by item):**
   Across all 24 year-by-subject panels (2018 to 2023), item accuracy declines monotonically with position within each 45-item block:
   - Languages (LC): `-3.93 p.p.` per +30 positions (`-0.175` logit)
   - Human Sciences (CH): `-3.07 p.p.` (`-0.134` logit)
   - Mathematics (MT): `-2.31 p.p.` (`-0.102` logit)
   - Natural Sciences (CN): `-1.06 p.p.` (`-0.045` logit)
2. **Null Immediate Task-Switching Effect (`q-1`):**
   ENEM area blocks never swap order, and INEP permutes contiguous sub-blocks (only 53 valid boundary items in 2023 vary in immediate predecessor). Controlling for Item FE, Booklet FE, and position, neither preceding item word count (`p = 0.64`), preceding item difficulty (`p = 0.16`), nor text-to-calculation transitions (`p = 0.88`) significantly affect accuracy.
3. **Differential Fatigue by Item Difficulty (`pos x b`):**
   Fatigue disproportionately penalizes easy anchor items (`b < 1.0`) while leaving difficult items near the guessing floor largely unchanged (`p = 7.9e-13` in MT 2023; `p = 2.7e-11` in CN 2023).
4. **3PL IRT Coherence Penalty Across 24 Mathematics Booklets (2018 to 2023):**
   Because INEP permutes booklets without balancing item difficulty across positions, accidental `corr(position, b)` systematically shifts final Mathematics IRT scores:
   - Meta-regression across 24 MT booklets (Day-1 adjusted): **`+11.45` IRT points per unit `r`** (`R^2 = 0.535`, `p = 4.9e-5`).
   - Survives Color FE placebo (`+11.68 pts/r`, `p = 0.00026`), 5%-95% trimmed raw hits (`+11.57 pts/r`, `p = 6.3e-5`), and Median IRT (`+17.11 pts/r`, `p = 0.00016`). Every booklet color (Yellow 2018, Blue 2019, Gray 2020/2022, Pink 2021/2023) won in the year it had the highest `corr(pos, b)`.
   - **Pure 3PL Coherence (holding raw hits fixed):** accounts for **67.4%** of the total score distortion (`+7.72 pts/r`, `p = 4.6e-5`).
5. **Exact 3PL EAP Counterfactual Audit (MT 2022):**
   Recalculating 3PL EAP scores directly from raw response strings and official INEP parameters reproduces official `NU_NOTA_MT` with `R^2 = 0.999998`, `RMSE = 0.16` pts, and `0.00` pt residual across all 4 booklets (`NU_NOTA_MT = 500.03 + 129.63 * theta_EAP`). Restoring marginal accuracy on just the **6 easy anchor items (`b < 1.0`)** shifted to positions 33-44 in the Blue booklet accounts for **+16.92 of the +17.69 pt gap (95.7%)**, and restoring all 43 valid items closes **99.2%** of the gap.

## Repository Structure

```text
.
├── CITATION.cff
├── LICENSE
├── README.md
├── requirements.txt
├── src/
│   ├── 01_download_data.py                  # Downloads ENEM 2018-2023 microdata & item tables
│   ├── 02_build_panel_2018_2023.py          # Full 17.17M panel + Two-Way FE + 24-booklet meta-regressions
│   ├── 03_audit_3pl_eap.py                  # Exact 3PL EAP reconstruction (R^2 = 0.999999)
│   ├── 03b_counterfactual_2022.py           # Counterfactual anchor-item decomposition for MT 2022
│   ├── 04_task_switching_and_quintiles_2023.py # Preceding-item (q-1) null test & ability quintiles
│   └── 05_generate_figures.py               # Publication-ready figures (300 DPI)
├── results/                                 # Pre-computed aggregated CSV outputs (no 1.5GB download needed)
└── figures/                                 # Generated figures
```

## Quick Start

```bash
pip install -r requirements.txt

# 1. Regenerate publication figures immediately from pre-computed CSVs in results/:
python3 src/05_generate_figures.py

# 2. Full replication from scratch (downloads ~1.5 GB of public INEP/Zenodo microdata):
python3 src/01_download_data.py
python3 src/02_build_panel_2018_2023.py
python3 src/03_audit_3pl_eap.py
python3 src/03b_counterfactual_2022.py
```

## Data Sources

- **INEP Official Open Microdata:** [https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados/enem](https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados/enem)
- **Zenodo Reproducible Mirrors (2018-2023):**
  - Participant responses and IRT scores: `10.5281/zenodo.20130840`
  - Official `ITENS_PROVA` item parameters (`a, b, c`) and booklet positions: `10.5281/zenodo.18801899`
- **ENEM 2023 Item Texts (for word count and image metadata):** `maritaca-ai/enem` (`2023.jsonl`) on Hugging Face.

## License

MIT License (code). Underlying ENEM microdata are public open data provided by INEP (Ministry of Education, Brazil).

## Policy Mitigation: Difficulty-Balanced Anti-Cheating Assembly (`src/06_optimal_booklet_design.py`)

A lightweight stratified permutation and local-swap optimizer (`< 0.9s` CPU time per edition) enforces strict anti-cheating security (**zero position collisions** across the 4 booklets, mean pairwise displacement `15.1` to `16.8` positions) while equalizing item difficulty across positions:

- Reduces `max |corr(pos, b)|` across 2018-2023 from `0.20-0.47` to `< 0.001`.
- Reduces anchor-item (`b < 1.0`) mean position spread from `32.8` positions (2022) and `23.1` positions (2023) to `0.00` and `0.25` positions.
- Cuts counterfactual 3PL EAP max-min score distortion across the 4 booklets by **85.4%** in MT 2022 (`11.59` to `1.69` pts) and **84.3%** in MT 2023 (`7.91` to `1.24` pts).
