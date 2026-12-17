import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, t
from scipy.optimize import minimize

data = pd.read_parquet("Claims_Data_clean.parquet")
weeks = [4, 13, 26]
visits = [0, *weeks]
groups = ["Ex", "MMT+ex", "Sham+ex"]
arms = ["MMT+ex", "Sham+ex", "Ex"]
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


# 1. Missing follow-up
# A participant has data at a visit if any outcome is recorded there
# (satisfaction is not measured at baseline, so 10 outcomes are possible at week 0 and 11 later).
recorded = data["value"].notna().groupby(level=["subject", "group", "week"]).sum().unstack("week")
has_data = recorded > 0

print("\nCLAIM 5: OUTCOMES RECORDED PER PARTICIPANT AND VISIT (number of participants)")
print(recorded.apply(lambda column: column.value_counts()).fillna(0).astype(int)
      .rename_axis("outcomes recorded").to_string())

frequency = data.xs("Headache frequency", level="variable")["value"].unstack("week")

print("\nCLAIM 5: PARTICIPANTS WITHOUT DATA")
for week, audit in zip(weeks, [3, 7, 8]):
    check(f"No data at week {week}", int((~has_data[week]).sum()), audit)
    print(f"Same participants as missing headache frequency: "
          f"{has_data[week].equals(frequency[week].notna())}")

monotone = has_data[weeks].astype(int).cummin(axis=1).eq(has_data[weeks].astype(int)).all().all()
print(f"Dropout is monotone (no return after a missed visit): {monotone}")

baseline_only = ~has_data[weeks].any(axis=1)
check("Baseline data only", int(baseline_only.sum()), 3)
baseline_only_arm = baseline_only.groupby(level="group").sum()
check("Baseline data only, Sham+ex", int(baseline_only_arm["Sham+ex"]), 1)
check("Baseline data only, Ex", int(baseline_only_arm["Ex"]), 2)


# 2. Arm-by-visit counts against Figure 1 and the available-case analysis
figure1 = pd.DataFrame(
    {0: [33, 33, 33], 4: [33, 32, 31], 13: [30, 31, 31], 26: [30, 31, 30]},
    index=arms
)
available = has_data.groupby(level="group").sum().reindex(arms)
print("\nCLAIM 5: PARTICIPANTS WITH DATA BY ARM AND VISIT")
print(available.to_string())
print(f"Equal to the counts printed in Figure 1: {(available.to_numpy() == figure1.to_numpy()).all()}")

changes = data.sort_index().groupby(
    level=["subject", "group", "variable"]
).transform(lambda x: x - x.iloc[0]).sort_index()

print("\nCLAIM 5: PARTICIPANTS IN THE AVAILABLE-CASE WELCH COMPARISONS (headache frequency)")
for week in weeks:
    n = {
        arm: int(changes.loc[(slice(None), arm, "Headache frequency", week), "value"].notna().sum())
        for arm in arms
    }
    print(f"Week {week}: {n} | used {sum(n.values())}/99 | omitted {99 - sum(n.values())}")


# 3. MMT participants recorded in Figure 1 as having dropped out as recovered
# Figure 1 lists 3 MMT losses between weeks 4 and 13, all 'dropped out as recovered'.
mmt_frequency = frequency.xs("MMT+ex", level="group")
mmt_intensity = data.xs("Headache intensity", level="variable")["value"].unstack("week").xs(
    "MMT+ex", level="group"
)
recovered = mmt_frequency[4].notna() & mmt_frequency[13].isna()

print("\nCLAIM 5: MMT PARTICIPANTS LOST BETWEEN WEEKS 4 AND 13")
check("Participants", int(recovered.sum()), 3)
check("Week-4 headache days, the 3 lost", mmt_frequency.loc[recovered, 4].mean(), 3.33, 2)
check("Week-4 headache days, other MMT participants", mmt_frequency.loc[~recovered, 4].mean(), 2.63, 2)
check("Week-4 intensity, the 3 lost", mmt_intensity.loc[recovered, 4].mean(), 5.63, 2)
check("Week-4 intensity, other MMT participants", mmt_intensity.loc[~recovered, 4].mean(), 4.78, 2)
print(f"Other MMT participants: {int((~recovered).sum())}")


# 4. Missing-data sensitivity: week-26 headache frequency, MMT+ex minus Ex
def welch_change(wide, week, base="MMT+ex", comparator="Ex"):
    change = wide[week] - wide[0]
    x1 = change.xs(base, level="group").dropna()
    x2 = change.xs(comparator, level="group").dropna()
    ci = ttest_ind(x1, x2, equal_var=False).confidence_interval(confidence_level=0.95)
    return x1.mean() - x2.mean(), ci.low, ci.high, len(x1), len(x2)


bocf = frequency[visits].copy()
for week in weeks:
    bocf[week] = bocf[week].fillna(bocf[0])
locf = frequency[visits].ffill(axis=1)


# Marginal GLS on all observed measurements (REML, unstructured covariance), as in Claims_C4.py
def gls_reml_unstructured(variable):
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
            return beta * scale + center, np.linalg.inv(A) * s2 * scale**2, N - p, N
        return logdet + np.linalg.slogdet(A)[1] + (N - p) * np.log(s2)

    fit = minimize(
        evaluate,
        np.zeros(9),
        method="L-BFGS-B",
        bounds=[(-5, 5)] * 3 + [(None, None)] * 6,
        options={"ftol": 1e-12, "gtol": 1e-6, "maxiter": 2000}
    )
    print(f"{variable} | UN | Converged: {fit.success}")
    if not fit.success:
        raise RuntimeError(f"GLS optimisation failed: {fit.message}")
    return evaluate(fit.x, return_fit=True)


print("\nCLAIM 5: GLS FIT")
beta, V, df, n_obs = gls_reml_unstructured("Headache frequency")
c = np.zeros(12)
ai = 4 * groups.index("MMT+ex")
bi = 4 * groups.index("Ex")
j = visits.index(26)
c[ai + j] = 1
c[ai] = -1
c[bi + j] = -1
c[bi] = 1
gls_difference = c @ beta
gls_margin = t.ppf(0.975, df) * np.sqrt(c @ V @ c)
print(f"Observations used: {n_obs} (all observed measurements of all 99 participants)")

sensitivity = pd.DataFrame(
    {
        "Available cases (Welch)": welch_change(frequency, 26),
        "GLS, all observed (REML, UN)": (
            gls_difference, gls_difference - gls_margin, gls_difference + gls_margin, 33, 33
        ),
        "Last value carried forward (Welch)": welch_change(locf, 26),
        "Baseline carried forward (Welch)": welch_change(bocf, 26),
    },
    index=["difference", "ci_lower", "ci_upper", "n_MMT", "n_Ex"]
).T
sensitivity[["n_MMT", "n_Ex"]] = sensitivity[["n_MMT", "n_Ex"]].astype(int)

print("\nCLAIM 5: WEEK-26 HEADACHE FREQUENCY, MMT+ex MINUS Ex (days/month)")
print(sensitivity.round(4).to_string())

check("Available cases", sensitivity.loc["Available cases (Welch)", "difference"], -3.53, 2)
check("Marginal GLS", gls_difference, -3.44, 2)
check("Last value carried forward", sensitivity.loc["Last value carried forward (Welch)", "difference"], -3.36, 2)
check("Baseline carried forward", sensitivity.loc["Baseline carried forward (Welch)", "difference"], -3.21, 2)
check("Baseline carried forward, upper limit", sensitivity.loc["Baseline carried forward (Welch)", "ci_upper"], -2.40, 2)
print(f"All four estimates negative with intervals excluding zero: {(sensitivity['ci_upper'] < 0).all()}")

print(f"\nAudit values reproduced: {sum(checks)}/{len(checks)}")


# Text (checked in the article, not computed here):
# Abstract: 'intention-to-treat analysis' (p. 224); Methods: 'Inferential statistics were conducted
# according to the principle of intention to treat' (p. 226), with no statement on missing outcomes.
# Figure 1 (p. 227): MMT 'dropped out as recovered (n = 3)' between weeks 4 and 13.

# Result:
# 3, 7 and 8 of 99 participants have no data at weeks 4, 13 and 26 (the same participants who lack
# headache frequency); every follow-up visit is either complete (11 outcomes) or empty, dropout is
# monotone and the arm-by-visit counts equal Figure 1. Three participants (1 Sham+ex, 2 Ex) have
# baseline data only. The available-case comparisons use 96, 92 and 91 of the 99 participants.
# The 3 MMT participants lost after week 4 had week-4 means of 3.33 headache days and 5.63
# intensity points, against 2.63 and 4.78 for the other 30 MMT participants.
# Week-26 frequency, MMT+ex minus Ex: available cases -3.53, marginal GLS -3.44, last value carried
# forward -3.36, baseline carried forward -3.21 (upper limit -2.40); all four exclude zero.
# All 16 audit values are reproduced.
