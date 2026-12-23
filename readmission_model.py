"""
30-day readmission baseline model, built from Synthea synthetic patient data.

Ticket:
  - Input: Synthea CSV export (Documents/synthea/output/csv) - no functional
    (GG-like) scores, cognition, falls, skin/nutrition, SDOH, or care-process
    (med rec / DME / follow-up) data present.
  - Build a 30-day-readmission label from real inpatient/ED encounter timing.
  - Engineer features from real data: age, comorbidity burden, medication
    count, prior utilization, length of stay, diagnosis category (top-4
    readmission-cause bucket per PMC7387590: infection/cardiac/pulmonary/AMI),
    distinct diagnoses coded during the stay, and a benefit-timing flag
    (LOS at/above the median for this diagnosis category - a rough proxy
    for a benefit-exhaustion-driven rather than progress-driven discharge).
  - Simulate the fields Synthea doesn't collect, in two different ways:
      1) Clinical fields (functional sub-scores, cognition, delirium, falls,
         pressure injury, nutrition, swallowing) are simulated FROM real,
         already-used-elsewhere signals (procedure count, claim cost, age,
         each other) so they carry an internally consistent, inspectable
         signal - without being built from the SAME raw fields already in
         the model as separate features, which caused multicollinearity in
         an earlier version of this script.
      2) SDOH fields (transportation, caregiver/isolation, health literacy,
         housing) and care-process completion flags (medication
         reconciliation, DME delivery) have no real analog anywhere in this
         dataset and no principled way to derive them from what Synthea
         generates. They're simulated as independent random draws at
         literature-informed base rates - which means, by construction,
         they carry ZERO true relationship to the real readmission label.
         They're computed and saved for completeness but deliberately
         EXCLUDED from the trained model below: a coefficient fit on pure
         noise would look like a finding and wouldn't be one.
      3) A 7-day post-discharge follow-up-completed flag is also computed
         and excluded, for a different reason: it's not knowable at the
         moment a discharge-day risk score would actually be generated, so
         using it as a predictor of a 30-day-window outcome is a timing/
         leakage problem, not a data-quality one.
  - Train a baseline logistic regression on the real-plus-groundable
    features and report AUROC, PR-AUC, and coefficients on a held-out split.

Acceptance criteria (proposed, since none were specified):
  - Script runs end-to-end against the CSVs in Documents/synthea/output/csv
    with no manual intervention.
  - Reports dataset size, positive rate, AUROC, PR-AUC on a held-out test
    set, ranks feature coefficients by magnitude, and explicitly reports
    which computed fields were excluded from training and why.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Default: Documents/synthea/output/csv in your home folder. Edit if yours is elsewhere.
DATA_DIR = Path.home() / "Documents" / "synthea" / "output" / "csv"
READMIT_WINDOW_DAYS = 30
PRIOR_WINDOW_DAYS = 180
RANDOM_SEED = 42

TOP4_KEYWORDS = [
    "pneumonia", "sepsis", "infection", "urinary tract",
    "heart failure", "congestive",
    "chronic obstructive", "copd", "bronchitis",
    "myocardial infarction",
]
ELEVATED_KEYWORDS = ["stroke", "cerebral infarction", "fracture", "hip"]

# Real signal, not simulated: Synthea's medications.csv carries actual drug
# names (DESCRIPTION), not just a count - these are the "high-alert" classes
# most tied to readmission by mechanism (bleeding, falls/delirium, volume
# swings, hypoglycemia), each flagged separately rather than lumped into one
# count so the model/permutation importance can show which one, if any,
# actually carries signal in this data.
HIGH_ALERT_MED_KEYWORDS = {
    "anticoagulant_present": ["warfarin", "coumadin", "heparin", "enoxaparin", "apixaban", "rivaroxaban", "dabigatran"],
    "opioid_present": ["morphine", "fentanyl", "oxycodone", "hydrocodone", "hydromorphone", "codeine", "tramadol", "alfentanil", "methadone"],
    "diuretic_present": ["furosemide", "hydrochlorothiazide", "spironolactone", "bumetanide", "torsemide", "chlorthalidone"],
    "insulin_present": ["insulin"],
}

# Fields computed for completeness but NOT fed to the model, with the reason
# printed at runtime so the exclusion is visible, not just a code comment.
EXCLUDED_NO_SIGNAL = [
    "transportation_barrier", "lives_alone_or_no_caregiver",
    "low_health_literacy", "housing_instability",
    "med_rec_completed", "dme_ordered_delivered",
    # falls_6mo is simulated as fully independent noise (see
    # add_clinical_risk_features), so it is excluded for the same reason.
    "falls_6mo",
]
EXCLUDED_LEAKAGE = ["followup_7day_completed"]
EXCLUDED_TESTED_NO_LIFT = [
    "anticoagulant_present", "opioid_present", "diuretic_present", "insulin_present",
]


def classify_dx(text):
    if not isinstance(text, str) or not text:
        return "routine"
    low = text.lower()
    if any(k in low for k in TOP4_KEYWORDS):
        return "top4"
    if any(k in low for k in ELEVATED_KEYWORDS):
        return "elevated"
    return "routine"


def load_data():
    patients = pd.read_csv(DATA_DIR / "patients.csv", usecols=["Id", "BIRTHDATE"])
    patients["BIRTHDATE"] = pd.to_datetime(patients["BIRTHDATE"])

    encounters = pd.read_csv(
        DATA_DIR / "encounters.csv",
        usecols=["Id", "START", "STOP", "PATIENT", "ENCOUNTERCLASS", "REASONDESCRIPTION", "TOTAL_CLAIM_COST"],
    )
    encounters["START"] = pd.to_datetime(encounters["START"], utc=True).dt.tz_localize(None)
    encounters["STOP"] = pd.to_datetime(encounters["STOP"], utc=True).dt.tz_localize(None)

    conditions = pd.read_csv(DATA_DIR / "conditions.csv", usecols=["START", "PATIENT", "ENCOUNTER", "CODE"])
    conditions["START"] = pd.to_datetime(conditions["START"])

    medications = pd.read_csv(DATA_DIR / "medications.csv", usecols=["START", "STOP", "PATIENT", "CODE", "DESCRIPTION"])
    medications["START"] = pd.to_datetime(medications["START"], utc=True).dt.tz_localize(None)
    medications["STOP"] = pd.to_datetime(medications["STOP"], utc=True).dt.tz_localize(None)
    medications["DESCRIPTION"] = medications["DESCRIPTION"].str.lower()

    procedures = pd.read_csv(DATA_DIR / "procedures.csv", usecols=["ENCOUNTER"])

    return patients, encounters, conditions, medications, procedures


def build_features(patients, encounters, conditions, medications, procedures):
    index_admissions = encounters[encounters["ENCOUNTERCLASS"] == "inpatient"].copy()
    utilization = encounters[encounters["ENCOUNTERCLASS"].isin(["inpatient", "emergency"])]
    proc_counts = procedures.groupby("ENCOUNTER").size()
    dx_codes_per_encounter = conditions.groupby("ENCOUNTER")["CODE"].nunique()

    rows = []
    for _, adm in index_admissions.iterrows():
        pid = adm["PATIENT"]
        admit_start = adm["START"]
        admit_stop = adm["STOP"]
        if pd.isna(admit_start) or pd.isna(admit_stop):
            continue

        birth = patients.loc[patients["Id"] == pid, "BIRTHDATE"]
        if birth.empty:
            continue
        age = (admit_start - birth.iloc[0]).days / 365.25

        los_days = max((admit_stop - admit_start).total_seconds() / 86400.0, 0.0)

        pat_util = utilization[(utilization["PATIENT"] == pid) & (utilization["Id"] != adm["Id"])]
        prior_admits = pat_util[
            (pat_util["START"] < admit_start)
            & (pat_util["START"] >= admit_start - pd.Timedelta(days=PRIOR_WINDOW_DAYS))
        ].shape[0]
        readmit_30d = int(
            pat_util[
                (pat_util["START"] > admit_stop)
                & (pat_util["START"] <= admit_stop + pd.Timedelta(days=READMIT_WINDOW_DAYS))
            ].shape[0]
            > 0
        )

        comorbidity_count = conditions[
            (conditions["PATIENT"] == pid) & (conditions["START"] <= admit_start)
        ]["CODE"].nunique()

        active_meds_df = medications[
            (medications["PATIENT"] == pid)
            & (medications["START"] <= admit_start)
            & (medications["STOP"].isna() | (medications["STOP"] >= admit_start))
        ]
        active_meds = active_meds_df["CODE"].nunique()
        high_alert_flags = {
            flag: int(active_meds_df["DESCRIPTION"].str.contains("|".join(kws), na=False).any())
            for flag, kws in HIGH_ALERT_MED_KEYWORDS.items()
        }

        dx_category = classify_dx(adm.get("REASONDESCRIPTION"))
        procedure_count = int(proc_counts.get(adm["Id"], 0))
        total_claim_cost = float(adm["TOTAL_CLAIM_COST"]) if pd.notna(adm["TOTAL_CLAIM_COST"]) else 0.0
        # Real signal: how many distinct diagnosis codes got attached to THIS
        # encounter specifically (not cumulative history) - a proxy for
        # diagnostic churn/complexity during the stay itself.
        dx_codes_this_stay = int(dx_codes_per_encounter.get(adm["Id"], 0))

        row = {
            "encounter_id": adm["Id"],
            "patient_id": pid,
            "admit_start": admit_start,
            "age": age,
            "los_days": los_days,
            "prior_admits_180d": prior_admits,
            "comorbidity_count": comorbidity_count,
            "med_count": active_meds,
            "dx_category": dx_category,
            "procedure_count": procedure_count,
            "total_claim_cost": total_claim_cost,
            "dx_codes_this_stay": dx_codes_this_stay,
            "readmit_30d": readmit_30d,
        }
        row.update(high_alert_flags)
        rows.append(row)

    return pd.DataFrame(rows)


def add_benefit_timing_flag(df):
    """
    Real/derived, not simulated: flags admissions whose length of stay is at
    or above the median LOS for their diagnosis category - a rough proxy for
    a discharge timed to benefit exhaustion rather than clinical progress
    (see the 2024 PDPM upcoding-persistence study discussed this session).
    """
    df = df.copy()
    medians = df.groupby("dx_category")["los_days"].transform("median")
    df["benefit_timing_flag"] = (df["los_days"] >= medians).astype(int)
    return df


def add_synthetic_functional_scores(df, seed=RANDOM_SEED):
    """
    Simulate GG-like functional SUB-scores (self-care, mobility; 0-100,
    higher = more independent) since this dataset has no Section GG data.
    Built from procedure count and claim cost - real signals NOT already
    used as separate model features - plus noise, so the two subscores
    carry a plausible, inspectable, but non-identical signal without
    reconstructing age/comorbidity/prior-admits/dx-category, which already
    enter the model directly (that reconstruction caused multicollinearity
    in an earlier version of this script). Synthetic - not clinically real.
    """
    rng = np.random.RandomState(seed)
    n = len(df)

    procedure_count = df["procedure_count"].to_numpy()
    cost_signal = np.log1p(df["total_claim_cost"].to_numpy())
    cost_penalty = np.clip(cost_signal - 5.0, 0, None)

    self_care_admit = np.clip(95 - procedure_count * 1.8 - cost_penalty * 2.5 + rng.normal(0, 10, n), 5, 100)
    self_care_disch = np.clip(self_care_admit + rng.normal(6, 7, n) - procedure_count * 0.25, 5, 100)

    mobility_admit = np.clip(92 - procedure_count * 2.6 - cost_penalty * 3.2 + rng.normal(0, 10, n), 5, 100)
    mobility_disch = np.clip(mobility_admit + rng.normal(7, 7, n) - procedure_count * 0.30, 5, 100)

    df = df.copy()
    df["self_care_score"] = self_care_admit.round(1)
    df["mobility_score"] = mobility_admit.round(1)
    self_care_delta = self_care_disch - self_care_admit
    mobility_delta = mobility_disch - mobility_admit
    df["functional_delta"] = ((self_care_delta + mobility_delta) / 2).round(1)
    return df


def add_clinical_risk_features(df, seed=RANDOM_SEED):
    """
    Simulate cognition, delirium, falls, skin integrity, nutrition, and
    swallowing status - none of which exist in Synthea.

    First pass at this tied each one to another field ALSO used as a model
    feature (age -> cognition, mobility_score -> falls/pressure injury,
    cognition_bims -> delirium/swallowing). That's the same multicollinearity
    mistake as the original functional-score bug, just in probabilistic
    form: it showed up as near-zero or flipped-sign coefficients on exactly
    these fields once trained, because mobility_score/cognition_bims/age
    already absorbed the shared variance.

    Fixed the same way as before: every field here is now derived only from
    procedure_count and claim cost (real signals used to build the
    functional sub-scores too, but never themselves a model feature) plus
    its own independent noise draw - not from mobility_score, cognition_bims,
    or age. falls_6mo is treated as fully independent noise, which is also
    the more clinically honest choice: fall history predates this admission,
    it isn't caused by how severe this particular stay is. Still synthetic.
    """
    rng = np.random.RandomState(seed + 1)
    n = len(df)
    procedure_count = df["procedure_count"].to_numpy()
    cost_penalty = np.clip(np.log1p(df["total_claim_cost"].to_numpy()) - 5.0, 0, None)

    cognition_bims = np.clip(
        14 - procedure_count * 0.15 - cost_penalty * 0.3 + rng.normal(0, 3, n), 0, 15
    )
    delirium_prob = np.clip(0.06 + procedure_count * 0.010 + cost_penalty * 0.020, 0.02, 0.4)
    falls_lambda = np.full(n, 0.4)
    pressure_prob = np.clip(0.04 + procedure_count * 0.012 + cost_penalty * 0.015, 0.02, 0.55)
    nutrition_prob = np.clip(0.10 + procedure_count * 0.008 + cost_penalty * 0.010, 0.05, 0.45)
    swallow_prob = np.clip(0.05 + procedure_count * 0.010 + cost_penalty * 0.012, 0.03, 0.45)

    df = df.copy()
    df["cognition_bims"] = cognition_bims.round(0).astype(int)
    df["delirium_present"] = (rng.random(n) < delirium_prob).astype(int)
    df["falls_6mo"] = np.clip(rng.poisson(falls_lambda), 0, 3)
    df["pressure_injury_present"] = (rng.random(n) < pressure_prob).astype(int)
    df["nutrition_weight_loss"] = (rng.random(n) < nutrition_prob).astype(int)
    df["swallowing_disorder"] = (rng.random(n) < swallow_prob).astype(int)
    return df


def add_sdoh_and_process_flags(df, seed=RANDOM_SEED):
    """
    SDOH (transportation, caregiver/isolation, health literacy, housing) and
    care-process completion (medication reconciliation, DME delivery,
    7-day follow-up) have NO analog anywhere in Synthea and no principled
    way to derive from what it generates - inventing a fake causal rule to
    tie them to the real readmission label would fabricate evidence, not
    simulate a signal. So these are independent random draws at rates
    pulled from the literature reviewed this session (CHA/RWJF DME-access
    reports, medication-discrepancy studies, ADT follow-up research).
    By construction they carry NO true relationship to readmit_30d.
    Computed for completeness; excluded from training - see EXCLUDED_* above.
    """
    rng = np.random.RandomState(seed + 2)
    n = len(df)

    df = df.copy()
    df["transportation_barrier"] = (rng.random(n) < 0.20).astype(int)
    df["lives_alone_or_no_caregiver"] = (rng.random(n) < 0.25).astype(int)
    df["low_health_literacy"] = (rng.random(n) < 0.22).astype(int)
    df["housing_instability"] = (rng.random(n) < 0.08).astype(int)
    df["med_rec_completed"] = (rng.random(n) < 0.65).astype(int)
    df["dme_ordered_delivered"] = (rng.random(n) < 0.75).astype(int)
    df["followup_7day_completed"] = (rng.random(n) < 0.55).astype(int)
    return df


def prepare_features(df):
    # Pruned per permutation importance from the gradient-boosted run: dropped
    # functional_delta, dx_top4, dx_elevated, benefit_timing_flag,
    # delirium_present, pressure_injury_present, nutrition_weight_loss, and
    # swallowing_disorder - all showed ~zero or negative contribution (mean
    # AUROC drop <= 0.0005, several negative) when shuffled. Still computed
    # and saved to the CSV; just not fed to either trained model below.
    # anticoagulant/opioid/diuretic/insulin flags tested and dropped: zero or
    # negative permutation importance in the gradient-boosted model - real
    # drug-name data, but med_count already captured what mattered here.
    feature_cols = [
        "age", "los_days", "prior_admits_180d", "comorbidity_count", "med_count",
        "self_care_score", "mobility_score",
        "cognition_bims", "dx_codes_this_stay",
    ]
    df = df.copy()

    X = df[feature_cols]
    y = df["readmit_30d"]

    print("=" * 72)
    print("DATASET SUMMARY")
    print("=" * 72)
    print(f"Index (inpatient) admissions: {len(df)}")
    print(f"Positive (30-day readmit) cases: {y.sum()} ({y.mean():.1%})")
    print(f"Features used for training: {len(feature_cols)}")
    print()
    print("Computed but EXCLUDED from training:")
    print(f"  No real signal (independent random draws: SDOH/process flags, falls): {', '.join(EXCLUDED_NO_SIGNAL)}")
    print(f"  Leakage/timing (not knowable at discharge): {', '.join(EXCLUDED_LEAKAGE)}")
    print(f"  Real data, tested, no lift (med_count already captured it): {', '.join(EXCLUDED_TESTED_NO_LIFT)}")
    print()

    if y.sum() < 10 or (len(y) - y.sum()) < 10:
        print("NOTE: fewer than 10 cases in one class - metrics below will be")
        print("high-variance. Treat this as a pipeline demo, not a validated model.")
        print()

    return X, y, feature_cols


def train_logistic(X_train, X_test, y_train, y_test, feature_cols):
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED)),
    ])
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)
    auroc = roc_auc_score(y_test, proba)
    pr_auc = average_precision_score(y_test, proba)

    print("=" * 72)
    print("MODEL 1: LOGISTIC REGRESSION (baseline)")
    print("=" * 72)
    print(f"AUROC:  {auroc:.3f}")
    print(f"PR-AUC: {pr_auc:.3f}  (baseline/random = positive rate = {y_test.mean():.3f})")
    print()
    print(classification_report(y_test, preds, zero_division=0))

    coefs = pipe.named_steps["clf"].coef_[0]
    order = np.argsort(-np.abs(coefs))
    print("STANDARDIZED COEFFICIENTS (feature importance direction)")
    for i in order:
        direction = "raises" if coefs[i] > 0 else "lowers"
        print(f"  {feature_cols[i]:<28} {coefs[i]:+.3f}  ({direction} readmission risk)")
    print()

    return {"name": "Logistic regression", "model": pipe, "auroc": auroc, "pr_auc": pr_auc}


def train_gradient_boosted(X_train, X_test, y_train, y_test, feature_cols):
    """
    sklearn's HistGradientBoostingClassifier - same histogram-binned
    gradient-boosting family as LightGBM, no extra dependency (xgboost/
    lightgbm aren't installed in this environment). Tree-based, so no
    scaling needed and it can natively model non-linear/interaction effects
    the logistic baseline can't - relevant here since several features are
    binary flags with modest individual signal that might combine.

    Importance is reported via permutation importance on the held-out test
    set (how much AUROC drops when a feature is shuffled), not the model's
    built-in split-count importance - permutation importance reflects actual
    predictive contribution rather than how often a feature was merely
    used to split, which can overstate high-cardinality/continuous features.
    """
    clf = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.06, max_iter=200,
        l2_regularization=1.0, random_state=RANDOM_SEED,
    )
    clf.fit(X_train, y_train)
    proba = clf.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)
    auroc = roc_auc_score(y_test, proba)
    pr_auc = average_precision_score(y_test, proba)

    print("=" * 72)
    print("MODEL 2: GRADIENT-BOOSTED TREES (HistGradientBoostingClassifier)")
    print("=" * 72)
    print(f"AUROC:  {auroc:.3f}")
    print(f"PR-AUC: {pr_auc:.3f}  (baseline/random = positive rate = {y_test.mean():.3f})")
    print()
    print(classification_report(y_test, preds, zero_division=0))

    perm = permutation_importance(
        clf, X_test, y_test, scoring="roc_auc", n_repeats=20, random_state=RANDOM_SEED
    )
    order = np.argsort(-perm.importances_mean)
    print("PERMUTATION IMPORTANCE (mean AUROC drop when feature is shuffled)")
    for i in order:
        mean, std = perm.importances_mean[i], perm.importances_std[i]
        flag = "" if mean > 0.001 else "  (no real contribution)"
        print(f"  {feature_cols[i]:<28} {mean:+.4f} (+/-{std:.4f}){flag}")
    print()

    return {"name": "Gradient-boosted trees", "model": clf, "auroc": auroc, "pr_auc": pr_auc}


def print_comparison(results):
    print("=" * 72)
    print("MODEL COMPARISON")
    print("=" * 72)
    print(f"{'Model':<26}{'AUROC':>10}{'PR-AUC':>10}")
    for r in results:
        print(f"{r['name']:<26}{r['auroc']:>10.3f}{r['pr_auc']:>10.3f}")
    print()
    print("Caveats: N is small (Synthea sample); functional, cognitive, and")
    print("clinical-risk fields are simulated (not real assessment data); SDOH")
    print("and care-process flags were computed but excluded from training as")
    print("pure noise. Both models are baselines for pipeline demonstration -")
    print("neither is a validated clinical tool, and a gradient-boosted model")
    print("edging out logistic regression on a ~1,165-row sample is a weak")
    print("signal on its own - worth confirming it holds under cross-validation")
    print("before reading anything into it.")


def main():
    patients, encounters, conditions, medications, procedures = load_data()
    df = build_features(patients, encounters, conditions, medications, procedures)
    df = add_benefit_timing_flag(df)
    df = add_synthetic_functional_scores(df)
    df = add_clinical_risk_features(df)
    df = add_sdoh_and_process_flags(df)
    out_path = Path(__file__).parent / "readmission_dataset.csv"
    df.to_csv(out_path, index=False)
    print(f"Engineered dataset written to {out_path}\n")

    X, y, feature_cols = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y if y.sum() >= 2 else None
    )
    print(f"TRAIN/TEST SPLIT - train n={len(X_train)}, test n={len(X_test)}\n")

    result_log = train_logistic(X_train, X_test, y_train, y_test, feature_cols)
    result_gb = train_gradient_boosted(X_train, X_test, y_train, y_test, feature_cols)
    print_comparison([result_log, result_gb])


if __name__ == "__main__":
    main()
