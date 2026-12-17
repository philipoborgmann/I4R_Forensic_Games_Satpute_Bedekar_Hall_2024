import numpy as np
import pandas as pd
from math import comb
from statistics import NormalDist
from scipy.stats import ttest_ind, rankdata

data = pd.read_parquet("Claims_Data_clean.parquet")
weeks = [4, 13, 26]
visits = [0, *weeks]
arms = ["MMT+ex", "Sham+ex", "Ex"]
comparators = [("MMT+ex", "Sham+ex"), ("MMT+ex", "Ex"), ("Sham+ex", "Ex")]
comparisons = [f"{a} vs {b}" for a, b in comparators]
outcomes = ["Flexion rotation test", "PPT suboccipital area", "PPT zygapophaseal joint area",
            "PPT upper trapezius muscle area", "PPT tibialis anterior muscle area"]
digits = {outcome: 0 if outcome == "Flexion rotation test" else 1 for outcome in outcomes}
checks = []

# Published Table 6: median (lower quartile to upper quartile); rows outcome x week x arm (MMT, Sham, Ex)
values6 = [
    # Flexion rotation test
    (26, 24, 29), (28, 25, 29), (27, 25, 29),
    (41, 38, 43), (30, 28, 34), (30, 29, 22),
    (43, 41, 44), (32, 30, 35), (32, 31, 34),
    (44, 43, 45), (33, 31, 35), (33, 31, 35),

    # PPT suboccipital
    (1.2, 0.8, 1.4), (1.3, 1.1, 1.5), (1.2, 0.8, 1.4),
    (1.4, 1.1, 1.5), (1.3, 1.1, 1.6), (1.3, 0.9, 1.5),
    (1.8, 1.6, 2.0), (1.4, 1.2, 1.6), (1.3, 0.9, 1.5),
    (1.9, 1.6, 2.1), (1.4, 1.2, 1.7), (1.3, 1.0, 1.6),

    # PPT zygapophyseal
    (1.2, 1.1, 1.4), (1.2, 1.0, 1.6), (1.3, 0.9, 1.5),
    (1.5, 1.3, 1.7), (1.2, 1.0, 1.6), (1.3, 1.0, 1.5),
    (1.5, 1.3, 1.7), (1.3, 1.0, 1.6), (1.3, 1.0, 1.5),
    (1.7, 1.4, 1.8), (1.3, 1.1, 1.7), (1.4, 1.1, 1.6),

    # PPT upper trapezius
    (2.4, 2.0, 2.6), (2.4, 2.0, 2.7), (2.5, 2.2, 2.6),
    (2.4, 2.0, 2.6), (2.4, 2.0, 2.7), (2.5, 2.2, 2.7),
    (2.5, 2.0, 2.7), (2.4, 2.0, 2.7), (2.5, 2.2, 2.7),
    (2.5, 2.2, 2.8), (2.4, 2.0, 2.8), (2.6, 2.2, 2.7),

    # PPT tibialis anterior
    (4.1, 3.3, 5.1), (4.0, 3.5, 4.6), (4.1, 3.3, 5.1),
    (6.4, 5.6, 7.2), (4.1, 3.6, 4.7), (4.1, 3.6, 4.7),
    (6.4, 5.7, 7.2), (4.1, 3.6, 4.7), (4.1, 3.6, 4.7),
    (6.9, 6.2, 7.7), (4.1, 3.7, 4.7), (4.1, 3.6, 4.8)
]

# Published Table 7: median between-group difference in change (95% CI); rows outcome x week x contrast
values7 = [
    # Flexion rotation test
    (11, 10, 13), (11, 9, 12), (0, -2, 1),
    (12, 10, 13), (11, 10, 13), (-1, -2, 1),
    (12, 10, 14), (12, 10, 13), (0, -2, 1),

    # PPT suboccipital
    (0.1, 0.1, 0.2), (0.1, 0.1, 0.2), (0.0, 0.0, 0.0),
    (0.6, 0.4, 0.7), (0.6, 0.4, 0.7), (0.0, 0.0, 0.1),
    (0.6, 0.4, 0.7), (0.6, 0.4, 0.8), (0.0, 0.0, 0.1),

    # PPT zygapophyseal
    (0.2, 0.1, 0.3), (0.2, 0.1, 0.2), (0.0, 0.0, 0.0),
    (0.3, 0.2, 0.3), (0.3, 0.2, 0.3), (0.0, -0.1, 0.0),
    (0.3, 0.3, 0.4), (0.3, 0.2, 0.4), (0.0, -0.1, 0.0),

    # PPT upper trapezius
    (0.0, 0.0, 0.1), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
    (0.1, 0.0, 0.1), (0.0, 0.0, 0.1), (0.0, -0.1, 0.0),
    (0.1, 0.0, 0.1), (0.1, 0.0, 0.1), (0.0, 0.0, 0.0),

    # PPT tibialis anterior
    (2.4, 2.1, 2.5), (2.4, 2.1, 2.5), (0.0, 0.0, 0.0),
    (1.7, 1.0, 2.2), (1.7, 1.0, 2.2), (0.0, 0.0, 0.0),
    (2.2, 1.8, 2.9), (2.1, 1.7, 2.8), (0.0, 0.0, 0.1)
]

table6 = pd.DataFrame(
    values6,
    index=pd.MultiIndex.from_product([outcomes, visits, arms], names=["variable", "week", "group"]),
    columns=["median", "q1", "q3"]
)
table7 = pd.DataFrame(
    values7,
    index=pd.MultiIndex.from_product([outcomes, weeks, comparisons], names=["variable", "week", "comparison"]),
    columns=["difference", "ci_lower", "ci_upper"]
)

changes = data.sort_index().groupby(
    level=["subject", "group", "variable"]
).transform(lambda x: x - x.iloc[0]).sort_index()


def half_up(x, digits=0):
    # Halves rounded away from zero, as in the printed tables (round() rounds halves to even)
    return np.sign(x) * np.floor(np.abs(x) * 10**digits + 0.5 + 1e-9) / 10**digits


def half_even(x, digits=0):
    return np.round(x, digits)


def check(label, observed, audit, digits=None):
    if digits is None:
        reproduced = bool(observed == audit)
        shown = observed
    else:
        reproduced = bool(np.isclose(half_up(observed, digits), audit, rtol=0, atol=1e-9))
        shown = f"{observed:.6g}"
    checks.append(reproduced)
    print(f"{label}: {shown} | audit: {audit} | reproduced: {reproduced}")


def sample(source, group, variable, week):
    return source.loc[(slice(None), group, variable, week), "value"].dropna()


def welch(source, base, comparator, variable, week):
    x1 = sample(source, base, variable, week)
    x2 = sample(source, comparator, variable, week)
    ci = ttest_ind(x1, x2, equal_var=False).confidence_interval(confidence_level=0.95)
    return x1.mean() - x2.mean(), ci.low, ci.high


def quartiles(group, variable, week, method):
    x = data.xs((group, variable, week), level=["group", "variable", "week"])["value"].dropna()
    return np.quantile(x.to_numpy(), [0.5, 0.25, 0.75], method=method)


def matches(recalculated, published, rounding):
    rounded = np.array([
        rounding(row, digits[variable])
        for variable, row in zip(recalculated.index.get_level_values("variable"), recalculated.to_numpy())
    ])
    return np.isclose(rounded, published.to_numpy(), rtol=0, atol=1e-9)


# Hodges-Lehmann estimate with rank-indexed limits: the median of all pairwise differences, and the
# K-th smallest and K-th largest pairwise differences, K one above the exact 2.5% quantile of the
# Mann-Whitney statistic (the audit's definition).
def mann_whitney_quantile(p, m, n):
    # Exact null distribution of U (counts for U = 0..m*n), then the smallest u with P(U <= u) >= p
    size = m * n + 1
    counts = [1] + [0] * (size - 1)
    for i in range(1, m + 1):
        k = n + i
        counts = [counts[u] - (counts[u - k] if u >= k else 0) for u in range(size)]
        for u in range(i, size):
            counts[u] += counts[u - i]
    total = comb(m + n, m)
    cumulative = 0
    for u, count in enumerate(counts):
        cumulative += count
        if cumulative / total >= p - 10 * np.finfo(float).eps:
            return u


def hodges_lehmann_rank(x, y, offset=1):
    differences = np.sort(np.subtract.outer(x.to_numpy(), y.to_numpy()).ravel())
    K = mann_whitney_quantile(0.025, len(x), len(y)) + offset
    return np.median(differences), differences[K - 1], differences[len(differences) - K]


# Hodges-Lehmann estimate and interval of R's wilcox.test(x, y, conf.int = TRUE, exact = FALSE):
# normal approximation with tie and continuity corrections, roots found as by R's uniroot (zeroin).
def r_zeroin(f, ax, bx, fa, fb, tol, maxit=1000):
    a, b, c, fc = ax, bx, ax, fa
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    for _ in range(maxit + 1):
        prev_step = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol_act = 2 * np.finfo(float).eps * abs(b) + tol / 2
        new_step = (c - b) / 2
        if abs(new_step) <= tol_act or fb == 0.0:
            return b
        if abs(prev_step) >= tol_act and abs(fa) > abs(fb):
            cb = c - b
            if a == c:
                t1 = fb / fa
                p = cb * t1
                q = 1.0 - t1
            else:
                q, t1, t2 = fa / fc, fb / fc, fb / fa
                p = t2 * (cb * q * (q - t1) - (b - a) * (t1 - 1.0))
                q = (q - 1.0) * (t1 - 1.0) * (t2 - 1.0)
            if p > 0:
                q = -q
            else:
                p = -p
            if p < (0.75 * cb * q - abs(tol_act * q) / 2) and p < abs(prev_step * q / 2):
                new_step = p / q
        if abs(new_step) < tol_act:
            new_step = tol_act if new_step > 0 else -tol_act
        a, fa = b, fb
        b += new_step
        fb = f(b)
        if (fb > 0 and fc > 0) or (fb < 0 and fc < 0):
            c, fc = a, fa
    return b


def hodges_lehmann_asymptotic(x, y, tol=1e-4):
    x = x.to_numpy(dtype=float)
    y = y.to_numpy(dtype=float)
    nx, ny = len(x), len(y)
    low, high = x.min() - y.max(), x.max() - y.min()

    def W(d, correct):
        ranks = rankdata(np.concatenate([x - d, y]))
        ties = np.unique(ranks, return_counts=True)[1].astype(float)
        dz = ranks[:nx].sum() - nx * (nx + 1) / 2 - nx * ny / 2
        correction = np.sign(dz) * 0.5 if correct else 0.0
        sigma = np.sqrt((nx * ny / 12) * ((nx + ny + 1) - (ties**3 - ties).sum() / ((nx + ny) * (nx + ny - 1))))
        return (dz - correction) / sigma

    def root(zq):
        if W(low, True) - zq <= 0:
            return low
        if W(high, True) - zq >= 0:
            return high
        return r_zeroin(lambda d: W(d, True) - zq, low, high, W(low, True) - zq, W(high, True) - zq, tol)

    z = NormalDist().inv_cdf(0.025)  # Wichura's AS 241, the algorithm of R's qnorm()
    estimate = r_zeroin(lambda d: W(d, False), low, high, W(low, False), W(high, False), tol)
    return estimate, root(-z), root(z)


# 1. Printed cells that differ from the deposit
print("\nCLAIM 6: TABLE 6 CELLS (type-7 quartiles of the deposit)")
for (variable, week, group), audit_limits, places in [
    (("Flexion rotation test", 4, "Ex"), (29, 32.5), 1),
    (("PPT tibialis anterior muscle area", 0, "Ex"), (3.58, 4.72), 2),
    (("PPT suboccipital area", 13, "Ex"), (1.0, 1.6), 1),
]:
    median, q1, q3 = quartiles(group, variable, week, "linear")
    printed = table6.loc[(variable, week, group)]
    print(f"\n{variable}, week {week}, {group}")
    print(f"Printed: {printed['median']:g} ({printed['q1']:g} to {printed['q3']:g}) | "
          f"deposit: {median:g} ({q1:g} to {q3:g})")
    check("Lower quartile", q1, audit_limits[0], places)
    check("Upper quartile", q3, audit_limits[1], places)

mmt_ta = quartiles("MMT+ex", "PPT tibialis anterior muscle area", 0, "linear")
print(f"\nMMT+ex tibialis anterior, week 0, deposit: {mmt_ta[0]:g} ({mmt_ta[1]:g} to {mmt_ta[2]:g}) | "
      f"printed for MMT+ex and for Ex: 4.1 (3.3 to 5.1)")

print("\nCLAIM 6: TABLE 3 CELLS (available-case Welch)")
difference, ci_lower, ci_upper = welch(changes, "MMT+ex", "Sham+ex", "Headache intensity", 26)
print(f"Intensity week 26, MMT+ex vs Sham+ex: {difference:.4f} ({ci_lower:.4f} to {ci_upper:.4f}) "
      f"| printed -2.4 (-2.9 to -1.7)")
check("Upper limit", ci_upper, -1.93, 2)
difference, ci_lower, ci_upper = welch(changes, "Sham+ex", "Ex", "Headache frequency", 4)
print(f"Frequency week 4, Sham+ex vs Ex: {difference:.4f} ({ci_lower:.4f} to {ci_upper:.4f}) "
      f"| printed -0 (0 to 1)")
check("Difference", difference, 0.33, 2)
check("Lower limit", ci_lower, -0.19, 2)
check("Upper limit", ci_upper, 0.85, 2)

print("\nCLAIM 6: TABLE 7 CELL (tibialis anterior, week 13, MMT+ex vs Ex; printed 1.7 (1.0 to 2.2))")
x1 = sample(changes, "MMT+ex", "PPT tibialis anterior muscle area", 13)
x2 = sample(changes, "Ex", "PPT tibialis anterior muscle area", 13)
asymptotic = hodges_lehmann_asymptotic(x1, x2)
rank_indexed = hodges_lehmann_rank(x1, x2)
print(f"R's asymptotic wilcox.test: {asymptotic[0]:.4f} ({asymptotic[1]:.4f} to {asymptotic[2]:.4f})")
print(f"Rank-indexed: {rank_indexed[0]:.4f} ({rank_indexed[1]:.4f} to {rank_indexed[2]:.4f})")
check("Asymptotic estimate", asymptotic[0], 1.62, 2)


# 2. Table 6: quartile definition
recalculated7 = pd.DataFrame(
    [quartiles(group, variable, week, "linear") for variable, week, group in table6.index],
    index=table6.index, columns=table6.columns
)
recalculated6 = pd.DataFrame(
    [quartiles(group, variable, week, "weibull") for variable, week, group in table6.index],
    index=table6.index, columns=table6.columns
)
type7 = matches(recalculated7, table6, half_up)
type6 = matches(recalculated6, table6, half_up)

print("\nCLAIM 6: TABLE 6, 60 CELLS (median and both quartiles must match at printed precision)")
print(f"Cells: {len(table6)}")
check("Medians matched (type 7)", int(type7[:, 0].sum()), 60)
check("Full cells matched, type 7 (R/Excel default)", int(type7.all(axis=1).sum()), 57)
check("Full cells matched, type 6 (SPSS-style)", int(type6.all(axis=1).sum()), 36)
print("\nType-7 mismatches:")
print(pd.concat({
    "Published": table6.loc[~type7.all(axis=1)],
    "Recalculated": recalculated7.loc[~type7.all(axis=1)].round(4)
}, axis=1).to_string())

even7 = matches(recalculated7, table6, half_even)
print(f"\nSensitivity, halves rounded to even instead of up (type 7): "
      f"{int(even7.all(axis=1).sum())}/60 full cells, {int(even7[:, 0].sum())}/60 medians")


# 3. Table 7: Hodges-Lehmann estimates with rank-indexed and asymptotic limits
def table7_results(estimator):
    rows = []
    for variable, week, comparison in table7.index:
        base, comparator = comparison.split(" vs ")
        rows.append(estimator(sample(changes, base, variable, week), sample(changes, comparator, variable, week)))
    return pd.DataFrame(rows, index=table7.index, columns=table7.columns)


rank_results = table7_results(hodges_lehmann_rank)
asymptotic_results = table7_results(hodges_lehmann_asymptotic)
rank_matches = matches(rank_results, table7, half_up).all(axis=1)
asymptotic_matches = matches(asymptotic_results, table7, half_up).all(axis=1)

print("\nCLAIM 6: TABLE 7, 45 CELLS (estimate and both limits must match at printed precision)")
print(f"Cells: {len(table7)}")
check("Rank-indexed limits", int(rank_matches.sum()), 45)
check("R's asymptotic interval", int(asymptotic_matches.sum()), 42)
print("\nAsymptotic mismatches:")
print(pd.concat({
    "Published": table7.loc[~asymptotic_matches],
    "Asymptotic": asymptotic_results.loc[~asymptotic_matches].round(4),
    "Rank-indexed": rank_results.loc[~asymptotic_matches].round(4)
}, axis=1).to_string())

exact_index = table7_results(lambda x, y: hodges_lehmann_rank(x, y, offset=0))
exact_matches = matches(exact_index, table7, half_up).all(axis=1)
print(f"\nSensitivity, K equal to the exact 2.5% quantile (the index of R's exact interval): "
      f"{int(exact_matches.sum())}/45")
print(pd.concat({
    "Published": table7.loc[~exact_matches],
    "K = quantile": exact_index.loc[~exact_matches].round(4)
}, axis=1).to_string())
print(f"Sensitivity, halves rounded to even, rank-indexed: "
      f"{int(matches(rank_results, table7, half_even).all(axis=1).sum())}/45")

print(f"\nAudit values reproduced: {sum(checks)}/{len(checks)}")


# Result:
# Table 6: the deposit gives 29 to 32.5 for the week-4 Ex flexion rotation quartiles (printed 29 to 22),
# 3.58 to 4.72 for the baseline Ex tibialis anterior quartiles (printed 3.3 to 5.1, a repeat of the MMT+ex
# cell) and 1.005 to 1.555 for the week-13 Ex suboccipital quartiles (printed 0.9 to 1.5).
# Table 3: the week-26 intensity upper limit against Sham+ex is -1.93 (printed -1.7); the week-4
# Sham+ex minus Ex frequency difference is +0.33 (-0.19 to 0.85), printed as -0 (0 to 1).
# Type-7 quartiles reproduce 60/60 medians and 57/60 full cells, type 6 36/60, with halves rounded up
# (rounding halves to even gives 52/60). Table 7: rank-indexed limits 45/45, R's asymptotic interval 42/45;
# with K equal to the exact quantile itself (the index of R's exact interval) 44/45.
# All 16 audit values are reproduced.
