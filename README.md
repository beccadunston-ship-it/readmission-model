# 30-Day Readmission Model

A baseline model that predicts whether a hospital stay will be followed by another hospital or ER visit within 30 days. It's built on [Synthea](https://synthetichealth.github.io/synthea/) synthetic patient data, so there's no real patient information here.

I built it to practice the part that matters most in healthcare data: making sure the numbers are honest.

## What it does

- Builds one row per inpatient stay (1,165 stays, 411 synthetic patients) from Synthea's raw CSV files.
- Labels a stay as a readmission if the same patient has an inpatient or ER visit within 30 days of discharge. 19.4% of stays are readmissions.
- Trains two models, logistic regression and gradient-boosted trees, and reports AUROC and PR-AUC on held-out data.

AUROC measures how well a model ranks a readmitted stay above one that wasn't. 0.5 is a coin flip; 1.0 is perfect.

## Features

**Real, from Synthea:** age, length of stay, hospital and ER visits in the prior 180 days, number of prior diagnoses, number of active medications, and number of diagnosis codes during the stay.

**Simulated:** Synthea has no functional, cognition or falls data. Self-care, mobility and cognition (BIMS) scores are simulated from procedure count and claim cost, plus noise. They're labeled as simulated in the code and the output.

## What I kept out, and why

- **7-day follow-up flag.** You wouldn't know it at discharge, when the score would be used. Using it would be leakage.
- **Social needs and care-process flags** (transportation, caregiver, housing, health literacy, med rec, equipment delivery). Synthea has no real version of these, so they're random. A model would find "patterns" in pure noise.
- **Falls.** Simulated as pure random noise, so it's computed but kept out of the model.
- **High-alert medication flags.** Real data, tested, but they added nothing beyond medication count.

## Results (AUROC)

| Check | Logistic regression | Gradient-boosted trees |
|---|---|---|
| Random 80/20 split (what the script runs) | 0.813 | 0.852 |
| 5-fold cross-validation, grouped by patient | 0.813 | 0.815 |
| Same, real features only | 0.794 | 0.803 |

**What the second row taught me:** the random split put the same patient in both the training and test sets (84 of 138 test patients). Grouping by patient shows the gradient-boosted model's edge came mostly from that overlap. Logistic regression held steady.

**The third row:** the simulated fields add only about 0.01 to 0.02 AUROC.

The grouped checks were run separately from the script. Next step: build the patient-grouped split into the script itself.

## Files

| File | What it does |
|---|---|
| `readmission_model.py` | Builds features, applies the exclusions, trains both models |
| `eval_timing_insight.py` | Looks at whether PT/OT evaluation timing during the stay relates to readmission (joins only, no model) |
| `readmission_dataset.csv` | The saved feature table |
| `eval_timing_insight.csv` | Output of the timing check |

## Run it

Generate a Synthea CSV export, set `DATA_DIR` in `readmission_model.py`, then:

```
python readmission_model.py
python eval_timing_insight.py
```

## Limits

Synthetic data, a small sample and simulated fields. This is a pipeline demo, not a clinical tool.
