import numpy as np
import pandas as pd
from statistics import NormalDist
from scipy.stats import ttest_ind, rankdata

data = pd.read_parquet("Claims_Data_clean.parquet")
weeks = [4, 13, 26]
checks = []

# Smallest worthwhile effects nominated in the Results (pp. 226-228)
thresholds = {
    "Headache frequency": 3,
    "Headache intensity": 1,
    "Headache duration": 7,
    "Medication": 2.5,
    "Headache Activities of Daily Living Index": 4.5,
    "Patient satisfaction score": 40,
    "Flexion rotation test": 5
}


def check(label, observed, audit):
    reproduced = bool(observed == audit)
    checks.append(reproduced)
    print(f"{label}: {observed} | audit: {audit} | reproduced: {reproduced}")


changes = data.sort_index().groupby(
    level=["subject", "group", "variable"]
).transform(lambda x: x - x.iloc[0]).sort_index()


def sample(source, group, variable, week):
    return source.loc[(slice(None), group, variable, week), "value"].dropna()


def welch(x1, x2):
    ci = ttest_ind(x1, x2, equal_var=False).confidence_interval(confidence_level=0.95)
    return x1.mean() - x2.mean(), ci.low, ci.high


# Hodges-Lehmann estimate and interval of R's wilcox.test(x, y, conf.int = TRUE, exact = FALSE),
# as in Claims_C6.py (Table 7 analysis of the flexion rotation test)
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


# 1. Sham+ex minus Ex on the seven outcomes with a nominated threshold (Tables 3, 5 and 7)
records = []
for variable, threshold in thresholds.items():
    for week in weeks:
        if variable == "Patient satisfaction score":
            method = "Welch, levels (Table 5)"
            estimate = welch(sample(data.sort_index(), "Sham+ex", variable, week),
                             sample(data.sort_index(), "Ex", variable, week))
        elif variable == "Flexion rotation test":
            method = "Hodges-Lehmann, change (Table 7)"
            estimate = hodges_lehmann_asymptotic(sample(changes, "Sham+ex", variable, week),
                                                 sample(changes, "Ex", variable, week))
        else:
            method = "Welch, change (Table 3)"
            estimate = welch(sample(changes, "Sham+ex", variable, week), sample(changes, "Ex", variable, week))
        records.append({
            "variable": variable,
            "week": week,
            "method": method,
            "threshold": threshold,
            "difference": estimate[0],
            "ci_lower": estimate[1],
            "ci_upper": estimate[2],
            "ci_inside_threshold": (estimate[1] > -threshold) and (estimate[2] < threshold)
        })

control = pd.DataFrame(records).set_index(["variable", "week"])

print("\nCLAIM 13: SHAM+ex MINUS Ex AGAINST THE ARTICLE'S THRESHOLDS")
print(control.round(4).to_string())
check("Outcome-by-visit cells", len(control), 21)
check("95% CIs wholly inside the threshold", int(control["ci_inside_threshold"].sum()), 21)
print(f"Largest |CI limit| as a share of the threshold: "
      f"{(control[['ci_lower', 'ci_upper']].abs().max(axis=1) / control['threshold']).max():.3f}")


# 2. Records behind the blinding, fidelity and safety statements
raw = pd.read_excel(
    "1-s2.0-S1836955324000572-mmc1.xls",
    sheet_name="Individual outcome data",
    header=None,
    engine="xlrd"
)
header = " ".join(str(value).strip() for value in raw.iloc[:2].to_numpy().ravel() if pd.notna(value)).lower()

print("\nCLAIM 13: DEPOSITED RECORDS")
check("Blinding columns", sum(term in header for term in ["blind", "belief"]), 0)
check("Session or adherence columns", sum(term in header for term in ["session", "attend", "adherence", "technique"]), 0)
check("Adverse-event columns", sum(term in header for term in ["adverse", "harm", "side effect"]), 0)


# 3. Exercise participants without follow-up (Figure 1: 'moved (n = 2)' before week 4)
recorded = data["value"].notna().groupby(level=["subject", "group", "week"]).sum().unstack("week")
no_follow_up = (recorded[weeks] == 0).all(axis=1).groupby(level="group").sum()

print("\nCLAIM 13: PARTICIPANTS WITH BASELINE DATA ONLY, BY ARM")
print(no_follow_up.to_string())
print(f"Ex participants without any follow-up: {int(no_follow_up['Ex'])} (Figure 1: moved, n = 2)")

print(f"\nAudit values reproduced: {sum(checks)}/{len(checks)}")


# Text (checked in the article, not computed here):
# Abstract, key points and Discussion: 'These benefits were not due to placebo effects' (pp. 224, 232) and
# 'not due to placebo, especially given the success of blinding' (p. 228); the argument rests on similar
# MMT contrasts against both controls (p. 228). Blinding: 'blinding was successful', belief that manual
# therapy was not received reported by 21 (MMT) and 20 (sham) participants, no denominators (p. 228).
# 'All participants received their allocated six intervention sessions' and 'No adverse events were
# reported' (p. 226); 'excellent adherence' (p. 232); Figure 1: two exercise participants 'moved' before
# week 4 (p. 227). The exercise component took 20 minutes/session and MMT 'an additional 10' (p. 225).

# Result:
# All 21 Sham+ex minus Ex intervals (5 headache outcomes, satisfaction and flexion rotation at 3 visits)
# lie wholly inside the article's thresholds; the largest limit reaches 75% of its threshold.
# The deposit holds no blinding, session, adherence or adverse-event columns, and 2 Ex participants have
# baseline data only (Figure 1: moved before week 4).
# All 5 audit values are reproduced.
