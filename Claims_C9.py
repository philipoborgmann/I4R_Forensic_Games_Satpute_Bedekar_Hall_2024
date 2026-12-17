import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

data = pd.read_parquet("Claims_Data_clean.parquet")
weeks = [4, 13, 26]
checks = []

# Smallest worthwhile effects nominated in the Results (pp. 226-227)
thresholds = {
    "Headache frequency": 3,
    "Headache intensity": 1,
    "Headache duration": 7,
    "Medication": 2.5,
    "Headache Activities of Daily Living Index": 4.5
}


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


# 1. Thresholds as a share of the pooled baseline mean
baseline_mean = data.xs(0, level="week")["value"].groupby(level="variable").mean()
shares = pd.DataFrame({
    "threshold": pd.Series(thresholds),
    "pooled_baseline_mean": baseline_mean.reindex(list(thresholds)),
})
shares["share_percent"] = 100 * shares["threshold"] / shares["pooled_baseline_mean"]
shares["twenty_percent_of_baseline"] = 0.2 * shares["pooled_baseline_mean"]

print("\nCLAIM 9: SMALLEST WORTHWHILE EFFECTS AS A SHARE OF THE POOLED BASELINE MEAN")
print(shares.round(4).to_string())
check("Intensity (%)", shares.loc["Headache intensity", "share_percent"], 14.8, 1)
check("Disability (%)", shares.loc["Headache Activities of Daily Living Index", "share_percent"], 15.9, 1)
check("Frequency (%)", shares.loc["Headache frequency", "share_percent"], 53, 0)
check("Duration (%)", shares.loc["Headache duration", "share_percent"], 46, 0)
check("Medication (%)", shares.loc["Medication", "share_percent"], 84, 0)


# 2. Week-13 contrasts against exercise alone under a 20% benchmark
twenty_intensity = shares.loc["Headache intensity", "twenty_percent_of_baseline"]
twenty_disability = shares.loc["Headache Activities of Daily Living Index", "twenty_percent_of_baseline"]
intensity_13 = welch(changes, "MMT+ex", "Ex", "Headache intensity", 13)
disability_13 = welch(changes, "MMT+ex", "Ex", "Headache Activities of Daily Living Index", 13)

print("\nCLAIM 9: WEEK 13, MMT+ex MINUS Ex (Welch)")
check("20% of baseline, intensity", twenty_intensity, 1.35, 2)
check("20% of baseline, disability", twenty_disability, 5.65, 2)
print(f"Intensity: {intensity_13[0]:.4f} ({intensity_13[1]:.4f} to {intensity_13[2]:.4f})")
check("Intensity estimate", intensity_13[0], -1.34, 2)
check("Intensity upper limit", intensity_13[2], -0.84, 2)
print(f"Disability: {disability_13[0]:.4f} ({disability_13[1]:.4f} to {disability_13[2]:.4f})")
check("Disability upper limit", disability_13[2], -4.73, 2)
print(f"Intensity estimate reaches the 20% benchmark: {intensity_13[0] <= -twenty_intensity}")
print(f"Disability interval wholly beyond the 20% benchmark: {disability_13[2] <= -twenty_disability}")
print(f"Disability interval wholly beyond the article's 4.5 points: {disability_13[2] <= -4.5}")


# 3. Grading of the MMT contrasts under the article's threshold and the 20% benchmark
grading_records = []
for variable in ["Headache intensity", "Headache Activities of Daily Living Index"]:
    for comparator in ["Sham+ex", "Ex"]:
        for week in weeks:
            difference, ci_lower, ci_upper = welch(changes, "MMT+ex", comparator, variable, week)
            for benchmark, value in [("article", thresholds[variable]),
                                     ("20% of baseline", shares.loc[variable, "twenty_percent_of_baseline"])]:
                grading_records.append({
                    "variable": variable,
                    "comparison": f"MMT+ex vs {comparator}",
                    "week": week,
                    "benchmark": benchmark,
                    "threshold": value,
                    "difference": difference,
                    "ci_upper": ci_upper,
                    "estimate_reaches": difference <= -value,
                    "ci_wholly_beyond": ci_upper <= -value
                })

grading = pd.DataFrame(grading_records).set_index(["variable", "comparison", "week", "benchmark"])
print("\nCLAIM 9: GRADING UNDER THE ARTICLE'S THRESHOLD AND A 20% BENCHMARK")
print(grading.round(4).to_string())

changed = grading.groupby(level=["variable", "comparison", "week"])[
    ["estimate_reaches", "ci_wholly_beyond"]
].nunique().gt(1).any(axis=1)
print("\nContrasts whose grading depends on the benchmark:")
print(changed[changed].index.tolist())

print(f"\nAudit values reproduced: {sum(checks)}/{len(checks)}")


# Text (checked in the article, not computed here):
# Methods: a 20% improvement for pain and disability estimated by patients in a benefit-harm
# trade-off study (p. 226, ref. 43); satisfaction threshold 'nominated by patients in this study'
# (p. 228); some thresholds 'could only be nominated based on the clinical experience of medical
# practitioners' (p. 228); protocol 'registered and published prospectively' (p. 225, ref. 38);
# recruitment 'between August 2019 and June 2023' (p. 226); ref. 38 is BMC Musculoskelet Disord
# 2021;22, a protocol for migraine, tension-type and cervicogenic headache (p. 233).

# Result:
# The thresholds are 14.8% (intensity) and 15.9% (disability) of the pooled baseline means, and 53%, 46%
# and 84% for frequency, duration and medication. Against 20% of baseline (1.35 and 5.65 points), the
# week-13 intensity estimate against Ex (-1.34) falls just short and the week-13 disability interval
# against Ex (upper limit -4.73) no longer lies wholly beyond the threshold. The 20% benchmark changes the
# grading of all four week-13 intensity and disability contrasts (the estimate for intensity against Ex,
# the interval for the other three) and of no week-4 or week-26 contrast.
# All 10 audit values are reproduced.
