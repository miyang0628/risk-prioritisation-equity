# Distributional incidence and governance of risk-based prioritisation

Reproducible code for measuring how the benefits and burdens of algorithmic
risk-based prioritisation are distributed across household-income groups in a
publicly financed health system, and for the group-fairness and governance
analysis that a pre-deployment review requires. The analysis uses a validated
sex-stratified diabetes-risk classifier applied to the Korea National Health and
Nutrition Examination Survey (KNHANES, 2020–2024).

> **Anonymised for review.** Author, affiliation, and target-journal identifiers
> have been removed. A full citation (authors, venue, year, DOI) will be added on
> acceptance.

---

## What this repository does

Starting from scored KNHANES records, the `analysis/` scripts quantify how a
fixed top-fraction prioritisation rule is distributed across household-income
strata. They compute segment-inclusion gaps, realised and within-segment
prevalence, formal group-fairness metrics (false-positive and false-negative rate
parity, equalised odds), subgroup discrimination and subgroup reliability, and a
missing-data analysis showing that the complete-case design makes the reported
disparities conservative. A survey-weighted robustness check confirms the income
gradient survives weighting. The notebooks reproduce the underlying scored data
(model fitting and calibration) so the analysis is self-contained.

## Repository layout

```
notebooks/
  01_data_preparation.ipynb            Build the analysis table from KNHANES waves
  02_eda_sample_characteristics.ipynb  Sample description and prevalence
  03_model_training_and_selection.ipynb  Fit the sex-stratified classifier
  04_calibration.ipynb                 Calibrate predicted probabilities
analysis/
  compute_fairness.py                  FPR/FNR/equalised-odds and subgroup AUC by income
  ece_by_income.py                     Subgroup calibration (ECE) by income quartile
  make_fairness_outputs.py             Assemble the fairness result tables
  missingness.py                       Income-patterned missingness analysis
  weighted_prev.py                     Survey-weighted prevalence robustness check
models/                                Trained classifier and calibrators
results/figures/                       Reliability-by-income figure
results/tables/                        Fairness and incidence tables (CSV)
```

## Data

The KNHANES microdata are **not** redistributed here. They are publicly available
from the Korea Disease Control and Prevention Agency. Place the survey waves under
a local `data/` directory (not tracked) before running the notebooks; the analysis
scripts read scored records written by the notebooks into `data/`.

## Reproducing

```bash
pip install -r requirements.txt
# run notebooks 01–04 to build and score the data, then:
cd analysis
python compute_fairness.py
python ece_by_income.py
python missingness.py
python weighted_prev.py
python make_fairness_outputs.py
```

## License

See `LICENSE`.

---

## Independent reproduction scripts (`analysis/reproduce_*.py`)

These standalone scripts rebuild the headline results directly from the KNHANES
SAS waves and the trained models in `models/`, without the notebooks. Run them from
the repository root with the survey waves placed in `data/` (e.g.
`data/hn20_all.sas7bdat` … `data/hn24_all.sas7bdat`):

```bash
python analysis/reproduce_01_prep.py          # rebuild the complete-case analytic table
python analysis/reproduce_02_score_delong.py  # OOF scoring + DeLong tests by income
python analysis/reproduce_03_sensitivity.py   # survey-weighted sensitivity analysis
python analysis/reproduce_04_lpm_logit.py     # LPM vs logistic test of the flagging gap
```

They write their outputs to `results/tables/` (`delong_income.csv`,
`sensitivity_weighted.csv`, `sensitivity_ratios.csv`, `lpm_logit.csv`).

Reproduced values (from KNHANES 2020–2024):

| Quantity | Value |
|---|---|
| Complete-case sample | 23,104 (retention 78.7%) |
| Subgroup AUC, male Q1 / Q4 | 0.696 / 0.801 |
| Subgroup AUC, female Q1 / Q4 | 0.700 / 0.844 |
| DeLong Q1 vs Q4, male | ΔAUC −0.105, z = −6.44, p < 0.001 |
| DeLong Q1 vs Q4, female | ΔAUC −0.144, z = −9.55, p < 0.001 |
| Survey-weighted flagging ratio Q1/Q4 | male 2.95→3.08, female 3.75→4.01 |
| Logistic OR (flagged, Q1 vs Q4) | male 4.58, female 12.14 (both p < 0.001) |

## Manuscript source (`paper/`)

`paper/` contains the LaTeX source of the manuscript (blinded version) and the
supplementary material, with the bibliography and figures, so the paper can be
rebuilt alongside the analysis.
