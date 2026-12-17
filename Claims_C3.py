import pandas as pd
from scipy.stats import ttest_ind
data = pd.read_parquet("Claims_Data_clean.parquet")
changes = data.sort_index().groupby(level= ["subject", "group", "variable"] ).transform(lambda x: x-x.iloc[0])



#C3a
results=[]
for week in [4,13,26]:
    comparators = ["Sham+ex", "Ex"]
    for comparator in comparators:
        x1 = changes.loc[
            (slice(None), "MMT+ex", "Headache duration", week),
            "value"
        ].dropna()

        x2 = changes.loc[
            (slice(None), comparator, "Headache duration", week),
            "value"
        ].dropna()

        ci = ttest_ind(
            x1, x2, equal_var=False
        ).confidence_interval(confidence_level=0.95)

        results.append({
            "week": week,
            "comparator": comparator,
            "difference": x1.mean() - x2.mean(),
            "ci_lower": ci.low,
            "ci_upper": ci.high
        })

C3a = pd.DataFrame.from_dict(results, orient = "columns")

threshold_a = -7

C3a["significant_benefit"] = C3a["ci_upper"] < 0

C3a["estimate_meets_threshold"] = (
    C3a["difference"] <= threshold_a
)

C3a["ci_meets_threshold"] = (
    C3a["ci_upper"] <= threshold_a
)

C3a["ci_spans_threshold"] = (
    (C3a["ci_lower"] < threshold_a)
    & (C3a["ci_upper"] > threshold_a)
)

C3a["ci_entirely_subthreshold"] = (
    C3a["ci_lower"] > threshold_a
)

print(C3a.round(3).to_string(index=False))

#C3b
results_b=[]
for week in [4,13,26]:
    comparators = ["Sham+ex", "Ex"]
    for comparator in comparators:
        x1 = changes.loc[
            (slice(None), "MMT+ex", "Headache Activities of Daily Living Index", week),
            "value"
        ].dropna()

        x2 = changes.loc[
            (slice(None), comparator, "Headache Activities of Daily Living Index", week),
            "value"
        ].dropna()

        ci = ttest_ind(
            x1, x2, equal_var=False
        ).confidence_interval(confidence_level=0.95)

        results_b.append({
            "week": week,
            "comparator": comparator,
            "difference": x1.mean() - x2.mean(),
            "ci_lower": ci.low,
            "ci_upper": ci.high
        })

C3b = pd.DataFrame.from_dict(results_b, orient = "columns")

threshold_b = -4.5

C3b["significant_benefit"] = C3b["ci_upper"] < 0

C3b["estimate_meets_threshold"] = (
    C3b["difference"] <= threshold_b
)

C3b["ci_meets_threshold"] = (
    C3b["ci_upper"] <= threshold_b
)

C3b["ci_spans_threshold"] = (
    (C3b["ci_lower"] < threshold_b)
    & (C3b["ci_upper"] > threshold_b)
)

C3b["ci_entirely_subthreshold"] = (
    C3b["ci_lower"] > threshold_b
)

print(C3b.round(3).to_string(index=False))

# C3a Results:
# All six treatment contrasts are statistically significant.
# No point estimate reaches the clinical threshold of -7.
# Week 4 and 13 CIs fall entirely short of the threshold.
# Week 26 CIs cross the clinical threshold.
# No CI establishes a clinically worthwhile benefit.
# The key-points box overstates the evidence for clinical relevance.


# C3b Results:
# All six treatment contrasts are statistically significant.
# Week 4 differences are -4.337 and -4.309.
# Neither Week 4 estimate meets the clinical threshold of -4.5.
# Both Week 4 CIs cross the clinical threshold.
# All Week 13 and 26 CIs exceed the required benefit.
# The Discussion overstates clinical relevance at Week 4.


# Conclusion:
# All numerical findings of Claim 3 are reproduced using Welch CIs.
# The inconsistencies in the manuscript are confirmed.