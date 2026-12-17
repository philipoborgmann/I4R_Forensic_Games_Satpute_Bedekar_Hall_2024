import pandas as pd
import numpy as np
from pathlib import Path


# 1. IMPORT CLEANED DATA

directory = Path(__file__).resolve().parent

data_main = pd.read_parquet(
    directory / "Claims_Data_clean.parquet",
    engine="pyarrow"
)

comparators = ["Sham+ex", "Ex"]
groups = ["Ex", "Sham+ex", "MMT+ex"]


# 2. CLAIM 2: PPT TIBIALIS ANTERIOR DATA ANOMALY

C2_data = data_main.xs(
    "PPT tibialis anterior muscle area",
    level="variable"
)["value"].unstack("week")

C2_changes = C2_data.sub(
    C2_data[0],
    axis=0
).drop(columns=0)

C2_controls = C2_changes.loc[
    C2_changes.index.get_level_values("group")
    .isin(comparators)
]

C2_absolute_controls = C2_data.loc[
    C2_data.index.get_level_values("group")
    .isin(comparators)
]


# 2.1 Frequency of identical changes across weeks

print("\nCLAIM 2: MOST FREQUENT CHANGES BY WEEK")

for week in C2_controls.columns:

    print(f"\nWeek {week}")

    print(
        C2_controls[week]
        .round(2)
        .value_counts()
        .head(10)
    )

# Result: +0.03 occurs 38 times at Week 4,
# zero times at Week 13 and four times at Week 26.


# 2.2 Exact occurrences of +0.03 by group and week

C2_counts_records = []

for group in groups:

    for week in C2_changes.columns:

        changes = (
            C2_changes
            .xs(group, level="group")[week]
            .dropna()
        )

        mask = np.isclose(
            changes,
            0.03,
            atol=1e-10,
            rtol=0
        )

        C2_counts_records.append({
            "group": group,
            "week": week,
            "n_observations": len(changes),
            "n_identical_changes": mask.sum(),
            "proportion": mask.mean()
        })

C2_counts = pd.DataFrame(C2_counts_records)

C2_counts = C2_counts.set_index(
    ["group", "week"]
).sort_index()

print("\nCLAIM 2: EXACT +0.03 CHANGES BY GROUP AND WEEK")
print(C2_counts.round(4))

C2_total_week4 = np.isclose(
    C2_controls[4],
    0.03,
    atol=1e-10,
    rtol=0
).sum()

print("\nTotal control observations with +0.03 at Week 4:")
print(C2_total_week4)

# Result: 38 of 63 participants.
# Ex: 18 of 31.
# Sham+ex: 20 of 32.
# MMT+ex: 0 of 33.


# 2.3 Comparison across anatomical sites and weeks

ppt_variables = [
    variable
    for variable in
    data_main.index.get_level_values("variable").unique()
    if variable.startswith("PPT")
]

C2_site_records = []

for variable in ppt_variables:

    data = data_main.xs(
        variable,
        level="variable"
    )["value"].unstack("week")

    changes = data.sub(
        data[0],
        axis=0
    ).drop(columns=0)

    controls = changes.loc[
        changes.index.get_level_values("group")
        .isin(comparators)
    ]

    for week in controls.columns:

        values = controls[week].dropna()

        counts = values.round(2).value_counts()

        if counts.empty:
            continue

        C2_site_records.append({
            "variable": variable,
            "week": week,
            "n_observations": len(values),
            "most_frequent_change": counts.index[0],
            "frequency": counts.iloc[0],
            "proportion": counts.iloc[0] / len(values),
            "n_exact_003": np.isclose(
                values,
                0.03,
                atol=1e-10,
                rtol=0
            ).sum()
        })

C2_site_comparison = pd.DataFrame(C2_site_records)

C2_site_comparison = C2_site_comparison.set_index(
    ["variable", "week"]
).sort_index()

print("\nCLAIM 2: COMPARISON ACROSS ALL PPT SITES")
print(C2_site_comparison.round(4).to_string())

print("\nCLAIM 2: ANATOMICAL COMPARISON AT WEEK 4")

print(
    C2_site_comparison.xs(
        4, level="week"
    ).round(4).to_string()
)

# Result: Maximum frequencies at Week 4:
# Tibialis anterior: 38.
# Suboccipital: 10.
# Upper trapezius: 12.
# Zygapophyseal joint: 9.


# 2.4 Standard deviations of individual changes

C2_change_std = (
    C2_changes
    .groupby(level="group")
    .std()
)

print("\nCLAIM 2: STANDARD DEVIATIONS OF CHANGES")
print(C2_change_std.round(4))

# Result: Week 4 standard deviations:
# Ex: 0.0356.
# Sham+ex: 0.0579.
# MMT+ex: 0.6921.


# 2.5 Between-person standard deviations

C2_absolute_std = (
    C2_data
    .groupby(level="group")
    .std()
)

print("\nCLAIM 2: STANDARD DEVIATIONS OF ABSOLUTE MEASUREMENTS")
print(C2_absolute_std.round(4))

# Result: Baseline standard deviations:
# Ex: 0.8127.
# Sham+ex: 0.9169.
# MMT+ex: 1.1293.


# 2.6 Matched-sample variability and correlation

C2_variability_records = []

for group in groups:

    data = C2_data.xs(
        group,
        level="group"
    )

    for week in [4, 13, 26]:

        matched = data[[0, week]].dropna()

        changes = matched[week] - matched[0]

        baseline_std = matched[0].std()
        followup_std = matched[week].std()
        change_std = changes.std()

        C2_variability_records.append({
            "group": group,
            "week": week,
            "n_observations": len(matched),
            "baseline_std": baseline_std,
            "followup_std": followup_std,
            "change_std": change_std,
            "baseline_to_change_sd_ratio": (
                baseline_std / change_std
                if change_std > 0 else np.nan
            ),
            "correlation": matched[0].corr(matched[week])
        })

C2_variability = pd.DataFrame(
    C2_variability_records
).set_index(
    ["group", "week"]
).sort_index()

print("\nCLAIM 2: MATCHED-SAMPLE VARIABILITY AND CORRELATION")
print(C2_variability.round(5).to_string())

# Result: Week 4 baseline-to-follow-up correlations:
# Ex: 0.99897.
# Sham+ex: 0.99798.
# MMT+ex: 0.79148.
# Control group correlations remain above 0.997 at Week 13.


# 2.7 Correlation matrices

print("\nCLAIM 2: CORRELATION MATRICES")

for group in groups:

    data = C2_data.xs(
        group,
        level="group"
    )

    print(f"\n{group}")
    print(data.corr().round(5))


# 2.8 Inspect individual observations with +0.03 changes

mask = np.isclose(
    C2_controls[4],
    0.03,
    atol=1e-10,
    rtol=0
)

C2_identical = C2_absolute_controls.loc[
    C2_controls.index[mask],
    [0, 4]
].copy()

C2_identical["change"] = (
    C2_identical[4] - C2_identical[0]
)

print("\nCLAIM 2: INDIVIDUAL OBSERVATIONS WITH EXACT +0.03 CHANGE")
print(C2_identical.round(6).to_string())


# 2.9 Exploratory measurement-grid diagnostics

grid_sizes = [0.01, 0.10]

C2_grid_records = []

for group in groups:

    data = C2_data.xs(
        group,
        level="group"
    )

    for week in data.columns:

        values = data[week].dropna().to_numpy()

        for grid in grid_sizes:

            on_grid = np.isclose(
                values,
                np.round(values / grid) * grid,
                atol=1e-10,
                rtol=0
            )

            C2_grid_records.append({
                "group": group,
                "week": week,
                "grid_size": grid,
                "n_observations": len(values),
                "n_on_grid": on_grid.sum(),
                "proportion_on_grid": on_grid.mean()
            })

C2_grid_results = pd.DataFrame(
    C2_grid_records
).set_index(
    ["group", "week", "grid_size"]
).sort_index()

print("\nCLAIM 2: EXPLORATORY MEASUREMENT-GRID DIAGNOSTICS")
print(C2_grid_results.round(4).to_string())

# Result: All measurements lie on the 0.01 grid.
# Only a minority lie on the 0.10 grid.
# Grid membership alone cannot explain or exclude the anomaly.


# 2.10 Sensitivity analysis

C2_adjusted = C2_changes.copy()

control_mask = (
    C2_adjusted.index.get_level_values("group")
    .isin(comparators)
)

change_mask = np.isclose(
    C2_adjusted[4],
    0.03,
    atol=1e-10,
    rtol=0
)

adjustment_mask = control_mask & change_mask

C2_adjusted.loc[adjustment_mask, 4] = 0

print("\nCLAIM 2: NUMBER OF ADJUSTED OBSERVATIONS")
print(adjustment_mask.sum())

# Result: 38 observations hypothetically adjusted.


# 2.11 Hodges-Lehmann treatment effect estimation

def hodges_lehmann(x, y):

    x = x.dropna().to_numpy()
    y = y.dropna().to_numpy()

    assert len(x) > 0
    assert len(y) > 0

    differences = np.subtract.outer(x, y)

    return np.median(differences)


C2_sensitivity_records = []

for group in comparators:

    x_original = C2_changes.xs(
        "MMT+ex",
        level="group"
    )[4]

    y_original = C2_changes.xs(
        group,
        level="group"
    )[4]

    x_adjusted = C2_adjusted.xs(
        "MMT+ex",
        level="group"
    )[4]

    y_adjusted = C2_adjusted.xs(
        group,
        level="group"
    )[4]

    original = hodges_lehmann(
        x_original,
        y_original
    )

    adjusted = hodges_lehmann(
        x_adjusted,
        y_adjusted
    )

    C2_sensitivity_records.append({
        "comparison": group,
        "original_effect": original,
        "adjusted_effect": adjusted,
        "absolute_change": abs(adjusted - original),
        "percentage_change": (
            (adjusted - original) / abs(original) * 100
            if original != 0 else np.nan
        )
    })

C2_sensitivity = pd.DataFrame(
    C2_sensitivity_records
).set_index("comparison")

print("\nCLAIM 2: SENSITIVITY ANALYSIS RESULTS")
print(C2_sensitivity.round(5).to_string())

# Result:
# MMT vs Sham: 2.42 -> 2.42.
# MMT vs Ex: 2.44 -> 2.45.
# Maximum absolute change: 0.01 kg/cm².
# The estimated treatment effects are practically unchanged
# under the hypothetical adjustment.