import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

data = pd.read_parquet("Claims_Data_clean.parquet")
variables = ["Headache frequency", "Headache intensity", "Headache duration",
             "Medication", "Headache Activities of Daily Living Index"]
weeks = [4, 13, 26]
checks = []


def half_up(x, digits=0):
    # Halves rounded away from zero, as in the printed tables (round() rounds halves to even)
    return np.sign(x) * np.floor(np.abs(x) * 10**digits + 0.5 + 1e-9) / 10**digits


def check(label, observed, audit, digits=None):
    if digits is None:
        reproduced = bool(observed == audit)
        shown = observed
    else:
        reproduced = bool(np.isclose(half_up(observed, digits), audit, rtol=0, atol=1e-9))
        shown = f"{observed:.6g}"
    checks.append(reproduced)
    print(f"{label}: {shown} | audit: {audit} | reproduced: {reproduced}")


changes = data.sort_index().groupby(
    level=["subject", "group", "variable"]
).transform(lambda x: x - x.iloc[0]).sort_index()


def sample(source, group, variable, week):
    return source.loc[(slice(None), group, variable, week), "value"].dropna()


def welch(source, base, comparator, variable, week):
    x1 = sample(source, base, variable, week)
    x2 = sample(source, comparator, variable, week)
    ci = ttest_ind(x1, x2, equal_var=False).confidence_interval(confidence_level=0.95)
    return x1.mean() - x2.mean(), ci.low, ci.high


# 1. Baseline headache intensity against the inclusion criterion (> 6 on a 10-cm VAS at enrolment)
baseline = data.xs(("Headache intensity", 0), level=["variable", "week"])["value"]
low = baseline[baseline <= 6]

print("\nCLAIM 8: BASELINE HEADACHE INTENSITY")
print(f"Participants with a baseline value: {baseline.notna().sum()}")
check("Intensity of 6 or lower", len(low), 7)
check("Intensity below 6", int((baseline < 6).sum()), 2)
check("Minimum", baseline.min(), 5.6, 1)
by_arm = low.groupby(level="group").size()
check("MMT+ex", int(by_arm.get("MMT+ex", 0)), 2)
check("Sham+ex", int(by_arm.get("Sham+ex", 0)), 2)
check("Ex", int(by_arm.get("Ex", 0)), 3)
print("Values of 6 or lower:", sorted(low.round(2).tolist()))

frequency = data.xs(("Headache frequency", 0), level=["variable", "week"])["value"]
print(f"\nMinimum baseline headache frequency: {frequency.min():g} days/month "
      f"(inclusion criterion: mean frequency of at least 1 per week)")


# 2. Sensitivity: the MMT+ex minus Ex contrasts without the seven participants
excluded = low.index.get_level_values("subject")
reduced = changes.loc[~changes.index.get_level_values("subject").isin(excluded)].sort_index()

sensitivity_records = []
for variable in variables:
    for week in weeks:
        original = welch(changes, "MMT+ex", "Ex", variable, week)
        without = welch(reduced, "MMT+ex", "Ex", variable, week)
        sensitivity_records.append({
            "variable": variable,
            "week": week,
            "difference": original[0],
            "difference_without_7": without[0],
            "shift": without[0] - original[0],
            "ci_lower_without_7": without[1],
            "ci_upper_without_7": without[2]
        })

sensitivity = pd.DataFrame(sensitivity_records).set_index(["variable", "week"])

print("\nCLAIM 8: MMT+ex MINUS Ex, WITH AND WITHOUT THE SEVEN PARTICIPANTS")
print(sensitivity.round(4).to_string())

largest = sensitivity["shift"].abs().idxmax()
check("Largest absolute shift", sensitivity["shift"].abs().max(), 0.44, 2)
print(f"Largest shift at: {largest}")
check("Week-26 frequency without the seven", sensitivity.loc[("Headache frequency", 26), "difference_without_7"], -3.56, 2)
same_sign = (np.sign(sensitivity["difference"]) == np.sign(sensitivity["difference_without_7"])).all()
excludes_zero = ((sensitivity["ci_upper_without_7"] < 0) | (sensitivity["ci_lower_without_7"] > 0)).all()
print(f"All 15 contrasts keep their sign: {same_sign}")
print(f"All 15 intervals without the seven exclude zero: {excludes_zero}")

print(f"\nAudit values reproduced: {sum(checks)}/{len(checks)}")


# Text (checked in the article, not computed here):
# Inclusion criterion 'headache intensity > 6 on a 10-cm visual analogue scale at enrolment' (p. 225);
# outcomes collected 'at baseline after enrolment' (p. 226); Figure 1 lists 'headache intensity > 6
# on the VAS (n = 3)' among the exclusion reasons (p. 227); 'There were no deviations from the
# study protocol' (p. 226). Screening values are not in the deposit.

# Result:
# 7 of 99 baseline intensities are 6 or lower (MMT+ex 2, Sham+ex 2, Ex 3) and 2 are below 6 (minimum 5.6).
# Excluding the seven moves no MMT+ex minus Ex headache estimate by more than 0.445 (duration, week 13);
# week-26 frequency becomes -3.56. All 15 contrasts keep their sign and their intervals exclude zero.
# All 8 audit values are reproduced.
