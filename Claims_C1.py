import pandas as pd
from pathlib import Path
from scipy.stats import ttest_ind


# 1. IMPORT CLEANED DATA

directory = Path(__file__).resolve().parent

data_main = pd.read_parquet(
    directory / "Claims_Data_clean.parquet",
    engine="pyarrow"
)

comparators = ["Sham+ex", "Ex"]


# 2. CLAIM 1: HEADACHE FREQUENCY

C1_data = data_main.xs(
    "Headache frequency",
    level="variable"
)


# 2.1 Absolute group means

C1_means = (
    C1_data
    .groupby(level=["week", "group"])["value"]
    .mean()
    .unstack("group")
)

print("\nCLAIM 1: ABSOLUTE GROUP MEANS")
print(C1_means.round(3))


# 2.2 Individual changes from baseline

C1_wide = C1_data["value"].unstack("week")

C1_changes = C1_wide.sub(
    C1_wide[0],
    axis=0
).drop(columns=0)


# 2.3 Mean changes by group

C1_change_means = (
    C1_changes
    .groupby(level="group")
    .mean()
    .T
)

print("\nCLAIM 1: MEAN CHANGES FROM BASELINE")
print(C1_change_means.round(3))


# 2.4 Between-group differences and Welch confidence intervals

C1_records = []

for week in C1_changes.columns:

    x1 = (
        C1_changes
        .xs("MMT+ex", level="group")[week]
        .dropna()
    )

    for group in comparators:

        x2 = (
            C1_changes
            .xs(group, level="group")[week]
            .dropna()
        )

        assert len(x1) > 1
        assert len(x2) > 1

        difference = x1.mean() - x2.mean()

        result = ttest_ind(
            x1,
            x2,
            equal_var=False
        )

        ci = result.confidence_interval(
            confidence_level=0.95
        )

        C1_records.append({
            "week": week,
            "comparison": group,
            "n_treatment": len(x1),
            "n_control": len(x2),
            "mean_treatment": x1.mean(),
            "mean_control": x2.mean(),
            "difference": difference,
            "ci_lower": ci.low,
            "ci_upper": ci.high,
            "p_value": result.pvalue,
            "df": result.df
        })

C1_results = pd.DataFrame(C1_records)

C1_results = C1_results.set_index(
    ["week", "comparison"]
).sort_index()


print("\nCLAIM 1: BETWEEN-GROUP DIFFERENCES")

print(
    C1_results[
        [
            "n_treatment",
            "n_control",
            "difference",
            "ci_lower",
            "ci_upper",
            "p_value"
        ]
    ].to_string()
)


# 2.5 Statistical and clinical significance

threshold = -3

C1_results["statistically_significant"] = (
    C1_results["p_value"] < 0.05
)

C1_results["significant_benefit"] = (
    C1_results["ci_upper"] < 0
)

C1_results["estimate_meets_threshold"] = (
    C1_results["difference"] <= threshold
)

C1_results["ci_meets_threshold"] = (
    C1_results["ci_upper"] <= threshold
)

C1_results["ci_spans_threshold"] = (
    (C1_results["ci_lower"] < threshold)
    & (C1_results["ci_upper"] > threshold)
)

print("\nCLAIM 1: CLINICAL THRESHOLD EVALUATION")

print(
    C1_results[
        [
            "significant_benefit",
            "estimate_meets_threshold",
            "ci_meets_threshold",
            "ci_spans_threshold"
        ]
    ].to_string()
)

# Result: All six comparisons are statistically significant.
# Neither Week 4 estimate meets the clinical threshold.
# All Week 13 and Week 26 confidence intervals cross the threshold.
# No confidence interval lies entirely within the worthwhile region.