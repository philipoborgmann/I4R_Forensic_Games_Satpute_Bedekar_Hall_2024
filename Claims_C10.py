import numpy as np
import pandas as pd
from scipy.stats import norm

data = pd.read_parquet("Claims_Data_clean.parquet")
weeks = [4, 13, 26]
visits = [0, *weeks]
arms = ["MMT+ex", "Sham+ex", "Ex"]
checks = []

# Summary used in the article: means (SD) in Table 2, medians (IQR) in Table 6
summaries = {
    "Headache frequency": "mean",
    "Headache intensity": "mean",
    "Headache duration": "mean",
    "Medication": "mean",
    "Headache Activities of Daily Living Index": "mean",
    "PPT suboccipital area": "median",
    "PPT zygapophaseal joint area": "median",
    "PPT upper trapezius muscle area": "median",
    "PPT tibialis anterior muscle area": "median",
    "Flexion rotation test": "median"
}
audit_rejections = {
    "Headache frequency": 12, "Medication": 12, "Headache duration": 7, "Headache intensity": 4,
    "Headache Activities of Daily Living Index": 1, "PPT suboccipital area": 1,
    "PPT zygapophaseal joint area": 0, "PPT upper trapezius muscle area": 5,
    "PPT tibialis anterior muscle area": 0, "Flexion rotation test": 9
}


def check(label, observed, audit):
    reproduced = bool(observed == audit)
    checks.append(reproduced)
    print(f"{label}: {observed} | audit: {audit} | reproduced: {reproduced}")


# Shapiro-Francia W' with Royston's (1993) normal approximation for the p value, as in nortest::sf.test
def shapiro_francia(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    m = norm.ppf((np.arange(1, n + 1) - 3 / 8) / (n + 1 / 4))
    w = np.corrcoef(x, m)[0, 1] ** 2
    u = np.log(n)
    v = np.log(u)
    mu = -1.2725 + 1.0521 * (v - u)
    sigma = 1.0308 - 0.26758 * (v + 2 / u)
    return w, norm.sf((np.log(1 - w) - mu) / sigma)


changes = data.sort_index().groupby(
    level=["subject", "group", "variable"]
).transform(lambda x: x - x.iloc[0]).sort_index()


def test_cells(source, cell_weeks):
    records = []
    for variable in summaries:
        for week in cell_weeks:
            for arm in arms:
                x = source.xs((arm, variable, week), level=["group", "variable", "week"])["value"].dropna()
                w, p = shapiro_francia(x)
                records.append({"variable": variable, "week": week, "group": arm, "n": len(x), "W": w, "p_value": p})
    return pd.DataFrame(records).set_index(["variable", "week", "group"])


# 1. Raw values, one cell per arm and visit (12 per outcome)
raw_cells = test_cells(data, visits)
raw_summary = pd.DataFrame({
    "summary_in_article": pd.Series(summaries),
    "cells": raw_cells.groupby(level="variable").size(),
    "rejected_p_below_0.05": (raw_cells["p_value"] < 0.05).groupby(level="variable").sum()
}).reindex(list(summaries))

print("\nCLAIM 10: SHAPIRO-FRANCIA ON RAW ARM-BY-VISIT CELLS")
print(raw_summary.to_string())
print(f"Cell sizes: {raw_cells['n'].min()} to {raw_cells['n'].max()}")
print(f"Smallest distance of a p value from 0.05: {(raw_cells['p_value'] - 0.05).abs().min():.4f}")

print("\nCLAIM 10: REJECTIONS AGAINST THE AUDIT")
for variable, audit in audit_rejections.items():
    check(f"{variable} ({summaries[variable]})", int(raw_summary.loc[variable, "rejected_p_below_0.05"]), audit)

means_rejected = raw_summary.loc[raw_summary["summary_in_article"] == "mean", "rejected_p_below_0.05"]
medians_rejected = raw_summary.loc[raw_summary["summary_in_article"] == "median", "rejected_p_below_0.05"]
print(f"\nOutcomes summarised as means, rejections: {means_rejected.to_dict()}")
print(f"Outcomes summarised as medians, rejections: {medians_rejected.to_dict()}")


# 2. Exploratory: the same test on change scores (9 cells per outcome)
change_cells = test_cells(changes, weeks)
change_summary = (change_cells["p_value"] < 0.05).groupby(level="variable").sum().reindex(list(summaries))

print("\nCLAIM 10: EXPLORATORY, SHAPIRO-FRANCIA ON CHANGE SCORES (of 9 cells)")
print(pd.DataFrame({
    "summary_in_article": pd.Series(summaries),
    "rejected_p_below_0.05": change_summary
}).to_string())

print(f"\nAudit values reproduced: {sum(checks)}/{len(checks)}")


