# Readmission Model

Leakage-aware 30-day readmission baseline (logistic regression + gradient-boosted trees) on Synthea synthetic data. Feeds the Discharge Coordination Board's Program Insights view.

## Run

Needs Synthea CSVs at `C:\Users\David Dunston\Documents\synthea\output\csv`.

```
python readmission_model.py
python eval_timing_insight.py
```

## Rules

- Keep leakage exclusions: simulated noise fields and the 7-day follow-up flag stay out of training.
- Report AUROC and PR-AUC; explain results in product terms.
