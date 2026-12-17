import pandas as pd
import numpy as np
from scipy.stats import ttest_ind, t
from scipy.optimize import minimize
from statsmodels.stats.multitest import multipletests

data = pd.read_parquet("Claims_Data_clean.parquet")
variables = ["Headache frequency", "Headache intensity", "Headache duration",
             "Medication", "Headache Activities of Daily Living Index"]
weeks = [4, 13, 26]
visits = [0, *weeks]
comparators = [("MMT+ex", "Sham+ex"), ("MMT+ex", "Ex"), ("Sham+ex", "Ex")]
comparisons = [f"{a} vs {b}" for a, b in comparators]
columns = ["difference", "ci_lower", "ci_upper"]
index = pd.MultiIndex.from_product(
    [variables, weeks, comparisons], names=["variable", "week", "comparison"]
)

# Published Table 3
values = [
    # Headache frequency
    (-3, -3, -2), (-2, -3, -2), (0, 0, 1),
    (-3, -4, -3), (-3, -4, -3), (0, -1, 1),
    (-4, -4, -3), (-4, -4, -3), (0, -1, 1),

    # Headache intensity
    (-0.8, -1.2, -0.4), (-0.7, -1.1, -0.2), (0.1, -0.3, 0.6),
    (-1.6, -2.1, -1.2), (-1.3, -1.8, -0.8), (0.3, -0.2, 0.7),
    (-2.4, -2.9, -1.7), (-2.1, -2.7, -1.6), (0.3, -0.2, 0.7),

    # Headache duration
    (-3, -5, -2), (-3, -4, -1), (1, -1, 2),
    (-4, -6, -2), (-4, -6, -1), (0, -1, 2),
    (-6, -9, -4), (-5, -8, -3), (1, -1, 3),

    # Headache medication
    (-1, -2, -1), (-1, -2, -1), (0, 0, 0),
    (-1, -2, -1), (-1, -2, -1), (0, -1, 1),
    (-1, -2, -1), (-1, -2, -1), (0, -1, 0),

    # Headache disability
    (-4, -5, -3), (-4, -5, -3), (0, -1, 1),
    (-7, -8, -6), (-6, -7, -5), (1, -1, 2),
    (-8, -10, -7), (-7, -9, -6), (1, -1, 3)
]

table3 = pd.DataFrame(values, index=index, columns=columns).sort_index()
changes = data.sort_index().groupby(
    level=["subject", "group", "variable"]
).transform(lambda x: x - x.iloc[0]).sort_index()


def empty_results():
    return pd.DataFrame(index=index, columns=columns, dtype=float).sort_index()


def sample(source, group, variable, week):
    return source.loc[(slice(None), group, variable, week), "value"].dropna()


def pairwise_results(source, equal_var=False):
    results = empty_results()
    p_values = pd.Series(index=results.index, dtype=float)
    for variable in variables:
        for week in weeks:
            for base, comparator in comparators:
                key = (variable, week, f"{base} vs {comparator}")
                x1 = sample(source, base, variable, week)
                x2 = sample(source, comparator, variable, week)
                test = ttest_ind(x1, x2, equal_var=equal_var)
                ci = test.confidence_interval(confidence_level=0.95)
                results.loc[key, columns] = [x1.mean() - x2.mean(), ci.low, ci.high]
                p_values.loc[key] = test.pvalue
    return results, p_values


def component_matches(results):
    rounded = results[columns].copy()
    intensity = rounded.index.get_level_values("variable") == "Headache intensity"
    rounded.loc[intensity, columns] = rounded.loc[intensity, columns].round(1)
    rounded.loc[~intensity, columns] = rounded.loc[~intensity, columns].round(0)
    return rounded.eq(table3[columns])


def significant(results):
    return (results["ci_upper"] < 0) | (results["ci_lower"] > 0)


def verify_results(results, method, expected, check_significance=True):
    matches = component_matches(results).all(axis=1)
    mismatches = matches.index[~matches]
    print(f"\n{method}")
    print(f"Matched cells: {matches.sum()}/45")
    print(f"Mismatched cells: {(~matches).sum()}/45")
    print(f"Audit's reported count: {expected}/45")
    print(f"Audit reproduced: {matches.sum() == expected}")
    print("\nMismatched cells:")
    print(pd.concat({
        "Published": table3.loc[mismatches, columns],
        "Recalculated": results.loc[mismatches, columns].round(4)
    }, axis=1).to_string())
    print("\nMismatched cell identifiers:", mismatches.tolist())
    if check_significance:
        mmt = results.index.get_level_values("comparison").str.startswith("MMT+ex")
        sig = significant(results)[mmt]
        sig_welch = significant(comparison_table.reindex(results.index))[mmt]
        print(f"Significant MMT contrasts: {sig.sum()}/30")
        print(f"Audit's significance count reproduced: {sig.sum() == 30}")
        print(f"Same significant MMT contrasts as Welch: {sig.equals(sig_welch)}")
    return matches


# Method 1: Available-case Welch
comparison_table, p_values = pairwise_results(changes)
repro_columns = [f"reproduced {column}" for column in columns]
table3[repro_columns] = component_matches(comparison_table).rename(columns=dict(zip(columns, repro_columns)))
table3["fully_reproduced"] = table3[repro_columns].eq(True).all(axis=1)
matched = table3["fully_reproduced"].sum()
mismatched = len(table3) - matched
mismatch_mask = ~table3["fully_reproduced"]
verify_results(comparison_table, "Available-case Welch", 44)
print("\nComponent-level mismatches:")
print(table3.loc[mismatch_mask].to_string())

# Method 2: Two-group pooled variance
pooled_two, _ = pairwise_results(changes, equal_var=True)
verify_results(pooled_two, "Two-group pooled variance", 44)

# Method 3: Three-group pooled error
pooled_three = empty_results()
groups = ["MMT+ex", "Sham+ex", "Ex"]
for variable in variables:
    for week in weeks:
        samples = {g: sample(changes, g, variable, week) for g in groups}
        n = {g: len(samples[g]) for g in groups}
        variances = {g: samples[g].var(ddof=1) for g in groups}
        df = sum(n.values()) - 3
        pooled_variance = sum((n[g] - 1) * variances[g] for g in groups) / df
        t_critical = t.ppf(0.975, df)
        for base, comparator in comparators:
            difference = samples[base].mean() - samples[comparator].mean()
            se = np.sqrt(pooled_variance * (1 / n[base] + 1 / n[comparator]))
            ci_low, ci_up = difference - t_critical * se, difference + t_critical * se
            pooled_three.loc[(variable, week, f"{base} vs {comparator}"), columns] = [
                difference, ci_low, ci_up
            ]
verify_results(pooled_three, "Three-group pooled error", 36)

# Method 4: Complete-case Welch (both definitions)
complete_case_mask = changes.groupby(
    level=["subject", "group", "variable"]
)["value"].transform("count") == 4
complete_changes = changes.loc[complete_case_mask].sort_index()
complete_welch, _ = pairwise_results(complete_changes)
verify_results(complete_welch, "Complete-case Welch", 34)

frequency = data.xs("Headache frequency", level="variable")["value"].unstack("week")
complete_ids = frequency[visits].dropna().index
complete_changes_freq = changes.loc[
    changes.index.droplevel(["variable", "week"]).isin(complete_ids)
].sort_index()
print(f"\nComplete-case participants: {len(complete_ids)}/99")
print(f"Audit's sample size reproduced: {len(complete_ids) == 91}")
print("Identical observations to previous complete-case sample:",
      complete_changes_freq.index.equals(complete_changes.index))
complete_welch_freq, _ = pairwise_results(complete_changes_freq)
verify_results(complete_welch_freq, "Frequency-based complete-case Welch", 34)

# Holm adjustment (statsmodels and manual implementation)
expected_lost = {
    ("Headache intensity", 4, "MMT+ex vs Ex"),
    ("Headache duration", 4, "MMT+ex vs Ex"),
    ("Headache duration", 13, "MMT+ex vs Ex")
}


def verify_holm(adjusted, method):
    result = pd.DataFrame({"p_value": p_values, "p_holm": adjusted})
    result["nominal_significant"] = result["p_value"] < 0.05
    result["holm_significant"] = result["p_holm"] < 0.05
    lost = result.loc[result["nominal_significant"] & ~result["holm_significant"]]
    nominal = result["nominal_significant"].sum()
    corrected = result["holm_significant"].sum()
    print(f"\nHolm adjustment ({method})")
    print(f"Nominally significant: {nominal}/45")
    print(f"Holm significant: {corrected}/45")
    print(f"Nominal count reproduced: {nominal == 30}")
    print(f"Holm count reproduced: {corrected == 27}")
    print("\nContrasts losing significance:")
    print(lost.to_string())
    print(f"Same contrasts as audit: {set(lost.index) == expected_lost}")
    return result, lost


holm_statsmodels, lost_statsmodels = verify_holm(
    multipletests(p_values, method="holm")[1], "statsmodels"
)
sorted_p = p_values.sort_values()
adjusted_p = (sorted_p * np.arange(len(sorted_p), 0, -1)).cummax().clip(upper=1)
holm, lost = verify_holm(adjusted_p.reindex(p_values.index), "manual")

# Significance robustness across the four change-score specifications
methods = {
    "Welch": comparison_table,
    "Pooled two": pooled_two,
    "Pooled three": pooled_three,
    "Complete-case Welch": complete_welch_freq
}
control_index = table3.index[table3.index.get_level_values("comparison") == "Sham+ex vs Ex"]
control_nonsig = pd.DataFrame(index=control_index)
for method, results in methods.items():
    control = results.reindex(control_index)
    control_nonsig[method] = (control["ci_lower"] <= 0) & (control["ci_upper"] >= 0)
    mmt = results.index.get_level_values("comparison").str.startswith("MMT+ex")
    count = significant(results)[mmt].sum()
    print(f"\n{method}")
    print(f"Significant MMT contrasts: {count}/30")
    print(f"Audit reproduced: {count == 30}")

nonsig_all = control_nonsig.all(axis=1).sum()
print("\nSham vs exercise comparisons")
print(control_nonsig.to_string())
print(f"Non-significant across all methods: {nonsig_all}/15")
print(f"Audit reproduced: {nonsig_all == 15}")

# Methods 5 and 6: REML GLS (unstructured and compound symmetry)
groups = ["Ex", "MMT+ex", "Sham+ex"]

def gls_reml(variable, structure):
    wide = data.xs(variable, level="variable")["value"].unstack("week").reindex(columns=visits)
    center = np.nanmean(wide.to_numpy())
    scale = np.nanstd(wide.to_numpy())
    blocks = []
    N = 0
    p = 12
    for g, group in enumerate(groups):
        Y = (wide.xs(group, level="group").to_numpy(dtype=float) - center) / scale
        masks = ~np.isnan(Y)
        for mask in np.unique(masks, axis=0):
            v = np.flatnonzero(mask)
            if len(v) == 0:
                continue
            Z = Y[(masks == mask).all(axis=1)][:, v]
            blocks.append((v, 4 * g + v, len(Z), Z.sum(axis=0), Z.T @ Z))
            N += Z.size

    def evaluate(params, return_fit=False):
        if structure == "CS":
            S = np.full((4, 4), params[0])
            np.fill_diagonal(S, 1)
        else:
            L = np.eye(4)
            L[range(1, 4), range(1, 4)] = np.exp(params[:3])
            L[np.tril_indices(4, -1)] = params[3:]
            S = L @ L.T
        A = np.zeros((p, p))
        b = np.zeros(p)
        q = 0.0
        logdet = 0.0
        for v, j, n, sy, yy in blocks:
            V = S[np.ix_(v, v)]
            W = np.linalg.inv(V)
            A[np.ix_(j, j)] += n * W
            b[j] += W @ sy
            q += np.sum(W * yy)
            logdet += n * np.linalg.slogdet(V)[1]
        beta = np.linalg.solve(A, b)
        s2 = (q - b @ beta) / (N - p)
        if return_fit:
            return beta * scale + center, np.linalg.inv(A) * s2 * scale**2, N - p
        return logdet + np.linalg.slogdet(A)[1] + (N - p) * np.log(s2)

    if structure == "CS":
        fit = minimize(
            evaluate,
            [0.3],
            method="L-BFGS-B",
            bounds=[(-0.33332, 0.9999)],
            options={"ftol": 1e-12, "gtol": 1e-7}
        )
    else:
        fit = minimize(
            evaluate,
            np.zeros(9),
            method="L-BFGS-B",
            bounds=[(-5, 5)] * 3 + [(None, None)] * 6,
            options={
                "ftol": 1e-12,
                "gtol": 1e-6,
                "maxiter": 2000
            }
        )
    print(f"{variable} | {structure} | Converged: {fit.success}")
    if not fit.success:
        raise RuntimeError(f"GLS optimisation failed: {fit.message}")
    return evaluate(fit.x, return_fit=True)

gls_results = {}
for structure, expected in [("UN", 32), ("CS", 23)]:
    results = empty_results()
    for variable in variables:
        beta, V, df = gls_reml(variable, structure)
        for week in weeks:
            for base, comparator in comparators:
                c = np.zeros(12)
                ai = 4 * groups.index(base)
                bi = 4 * groups.index(comparator)
                j = visits.index(week)
                c[ai + j] = 1
                c[ai] = -1
                c[bi + j] = -1
                c[bi] = 1
                difference = c @ beta
                se = np.sqrt(c @ V @ c)
                margin = t.ppf(0.975, df) * se
                results.loc[(variable, week, f"{base} vs {comparator}"), columns] = [
                    difference, difference - margin, difference + margin
                ]
    gls_results[structure] = results
    verify_results(results, f"GLS {structure}", expected, check_significance=False)
gls_unstructured = gls_results["UN"]
gls_compound_symmetry = gls_results["CS"]
