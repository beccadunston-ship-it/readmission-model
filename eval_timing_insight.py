"""
The "cheap discovery query" pitch, actually run: does PT/OT evaluation
timing during the index admission predict 30-day readmission, and what
does a readmission actually cost as part of the episode (not just the
index stay)? Uses the same real Synthea encounter/procedure data as
readmission_model.py - no ML, just a join and a groupby, which is the
whole point.
"""

import numpy as np
import pandas as pd
from pathlib import Path

# Default: Documents/synthea/output/csv in your home folder. Edit if yours is elsewhere.
DATA_DIR = Path.home() / "Documents" / "synthea" / "output" / "csv"
READMIT_WINDOW_DAYS = 30

PT_OT_KEYWORDS = ["physical therapy", "occupational therapy"]


def main():
    encounters = pd.read_csv(
        DATA_DIR / "encounters.csv",
        usecols=["Id", "START", "STOP", "PATIENT", "ENCOUNTERCLASS", "TOTAL_CLAIM_COST"],
    )
    encounters["START"] = pd.to_datetime(encounters["START"], utc=True).dt.tz_localize(None)
    encounters["STOP"] = pd.to_datetime(encounters["STOP"], utc=True).dt.tz_localize(None)

    procedures = pd.read_csv(DATA_DIR / "procedures.csv", usecols=["START", "PATIENT", "ENCOUNTER", "DESCRIPTION"])
    procedures["START"] = pd.to_datetime(procedures["START"], utc=True).dt.tz_localize(None)
    is_pt_ot = procedures["DESCRIPTION"].str.lower().str.contains("|".join(PT_OT_KEYWORDS), na=False)
    pt_ot = procedures[is_pt_ot]

    index_admissions = encounters[encounters["ENCOUNTERCLASS"] == "inpatient"].copy()
    utilization = encounters[encounters["ENCOUNTERCLASS"].isin(["inpatient", "emergency"])]

    rows = []
    for _, adm in index_admissions.iterrows():
        pid = adm["PATIENT"]
        admit_start, admit_stop = adm["START"], adm["STOP"]
        if pd.isna(admit_start) or pd.isna(admit_stop):
            continue

        stay_pt_ot = pt_ot[
            (pt_ot["PATIENT"] == pid)
            & (pt_ot["START"] >= admit_start)
            & (pt_ot["START"] <= admit_stop)
        ]
        if stay_pt_ot.empty:
            days_to_eval = None
        else:
            first = stay_pt_ot["START"].min()
            days_to_eval = (first - admit_start).total_seconds() / 86400.0

        if days_to_eval is None:
            bucket = "No PT/OT during stay"
        elif days_to_eval <= 1:
            bucket = "Day 0-1"
        elif days_to_eval <= 3:
            bucket = "Day 2-3"
        else:
            bucket = "Day 4+"

        pat_util = utilization[(utilization["PATIENT"] == pid) & (utilization["Id"] != adm["Id"])]
        readmit_window = pat_util[
            (pat_util["START"] > admit_stop)
            & (pat_util["START"] <= admit_stop + pd.Timedelta(days=READMIT_WINDOW_DAYS))
        ]
        readmit_30d = int(readmit_window.shape[0] > 0)
        readmit_cost = float(readmit_window["TOTAL_CLAIM_COST"].sum()) if readmit_30d else 0.0
        index_cost = float(adm["TOTAL_CLAIM_COST"]) if pd.notna(adm["TOTAL_CLAIM_COST"]) else 0.0

        rows.append({
            "eval_bucket": bucket,
            "readmit_30d": readmit_30d,
            "index_cost": index_cost,
            "episode_cost": index_cost + readmit_cost,
        })

    df = pd.DataFrame(rows)

    print("=" * 72)
    print("QUESTION: does PT/OT eval timing predict 30-day readmission?")
    print("=" * 72)
    order = ["Day 0-1", "Day 2-3", "Day 4+", "No PT/OT during stay"]
    summary = df.groupby("eval_bucket")["readmit_30d"].agg(["count", "mean"]).reindex(order).fillna(0)
    for bucket, row in summary.iterrows():
        print(f"  {bucket:<22} n={int(row['count']):<5} readmit rate={row['mean']:.1%}")
    print()

    print("=" * 72)
    print("QUESTION: what does episode cost (index + any 30-day readmission) look like?")
    print("=" * 72)
    cost_summary = df.groupby("readmit_30d")["index_cost", "episode_cost"].mean() if False else \
        df.groupby("readmit_30d").agg(index_cost=("index_cost", "mean"), episode_cost=("episode_cost", "mean"), n=("readmit_30d", "size"))
    for readmit, row in cost_summary.iterrows():
        label = "Readmitted within 30d" if readmit else "Not readmitted"
        print(f"  {label:<24} n={int(row['n']):<5} avg index cost=${row['index_cost']:,.0f}   avg EPISODE cost=${row['episode_cost']:,.0f}")
    print()

    out = Path(__file__).parent / "eval_timing_insight.csv"
    df.to_csv(out, index=False)
    print(f"Row-level data written to {out}")


if __name__ == "__main__":
    main()
