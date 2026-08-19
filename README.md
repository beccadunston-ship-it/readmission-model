# Readmission Model

Leakage-aware 30-day readmission baseline built from Synthea synthetic patient data. Trains logistic regression and gradient-boosted trees on real encounter features while explicitly excluding simulated noise fields and timing-leakage predictors.

Referenced in the **Discharge Coordination Board** Program Insights view as the underlying analysis pipeline.

## Run

Requires Synthea CSV exports at `Documents/synthea/output/csv` (or edit `DATA_DIR` in each script).

```powershell
cd readmission-model
python readmission_model.py
python eval_timing_insight.py
```

**Outputs:** `readmission_dataset.csv`, `eval_timing_insight.csv`, console metrics (AUROC, PR-AUC, coefficient rankings).

## What's in here

| File | Purpose |
|------|---------|
| `readmission_model.py` | Feature engineering, leakage exclusions, LR + HGB baseline |
| `eval_timing_insight.py` | PT/OT eval timing vs. readmission — no ML, just joins |
| `readmission_dataset.csv` | Saved feature matrix |
| `eval_timing_insight.csv` | Timing/cost insight export |

## Design notes

- **Real features:** age, comorbidity, meds, prior utilization, LOS, diagnosis category, benefit-timing flag
- **Excluded from training:** pure-noise SDOH/care-process simulators; 7-day follow-up flag (timing leakage)
- **Eval timing script:** tests whether PT/OT evaluation timing during the index admission predicts 30-day readmission

## Post-Acute Care Suite

| Module | Repo | Role |
|--------|------|------|
| **Easy-Function** | [Easy-Function](https://github.com/beccadunston-ship-it/Easy-Function) | Home function monitoring, trend alerts, PCP notifications |
| **Discharge Coordination Board** | [discharge-coordination-board](https://github.com/beccadunston-ship-it/discharge-coordination-board) | Caseload queue, Opportunity Index, OT eval workflow |
| **Bathroom Planner** | [bathroom-planner](https://github.com/beccadunston-ship-it/bathroom-planner) | Spatial DME fit analysis + OT-style recommendations |
| **Readmission Model** *(this repo)* | [readmission-model](https://github.com/beccadunston-ship-it/readmission-model) | Leakage-aware 30-day readmission baseline (Synthea) |

**Integration:** consumed by Discharge Board Program Insights. Wiring a live risk-score API into the board or Easy-Function is planned.

## Clinical note

Synthetic data and prototype models — not validated for clinical use.
