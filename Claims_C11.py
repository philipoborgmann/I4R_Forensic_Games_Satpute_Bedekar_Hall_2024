import numpy as np
import pandas as pd
from statsmodels.stats.power import TTestIndPower

data = pd.read_parquet("Claims_Data_clean.parquet")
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


# 1. Sample size from the stated inputs (p. 226): difference 2 days/month, SD 2.4, power 0.8,
# two-sided alpha 0.05, two-sample t test. statsmodels counts both rejection regions; R's
# power.t.test (strict = FALSE) counts one, which changes n only after the third decimal.
power = TTestIndPower()


def n_per_group(alpha):
    return power.solve_power(effect_size=2 / 2.4, alpha=alpha, power=0.8, ratio=1.0, alternative="two-sided")


scenarios = pd.DataFrame({
    "alpha": [0.05, 0.05 / 3, 0.05 / 2],
    "n_per_group": [n_per_group(0.05), n_per_group(0.05 / 3), n_per_group(0.05 / 2)]
}, index=["Stated inputs", "Bonferroni, three comparisons", "Bonferroni, two comparisons"])
scenarios["n_rounded_up"] = np.ceil(scenarios["n_per_group"]).astype(int)
scenarios["10% loss, n / 0.9"] = np.ceil(scenarios["n_rounded_up"] / 0.9 - 1e-9).astype(int)
scenarios["10% loss, n x 1.1"] = np.ceil(scenarios["n_rounded_up"] * 1.1 - 1e-9).astype(int)

print("\nCLAIM 11: SAMPLE SIZE PER GROUP")
print(scenarios.round(4).to_string())

check("Stated inputs", scenarios.loc["Stated inputs", "n_per_group"], 23.6, 1)
check("Stated inputs, rounded up", int(scenarios.loc["Stated inputs", "n_rounded_up"]), 24)
check("Stated inputs, 10% loss (24 / 0.9)", scenarios.loc["Stated inputs", "n_rounded_up"] / 0.9, 26.7, 1)
check("Stated inputs, 10% loss, rounded up", int(scenarios.loc["Stated inputs", "10% loss, n / 0.9"]), 27)
check("Bonferroni, three comparisons", scenarios.loc["Bonferroni, three comparisons", "n_per_group"], 31.6, 1)
check("Bonferroni, three comparisons, rounded up", int(scenarios.loc["Bonferroni, three comparisons", "n_rounded_up"]), 32)
check("Bonferroni, two comparisons", scenarios.loc["Bonferroni, two comparisons", "n_per_group"], 28.7, 1)
check("Bonferroni, two comparisons, rounded up", int(scenarios.loc["Bonferroni, two comparisons", "n_rounded_up"]), 29)
check("Bonferroni, two comparisons, 10% loss (29 / 0.9), rounded up",
      int(scenarios.loc["Bonferroni, two comparisons", "10% loss, n / 0.9"]), 33)
print(f"Scenarios that give the reported 33/group: "
      f"{[(name, rule) for name in scenarios.index for rule in ['10% loss, n / 0.9', '10% loss, n x 1.1'] if scenarios.loc[name, rule] == 33]}")


# 2. Planning values against the observed baseline
baseline = data.xs(("Headache frequency", 0), level=["variable", "week"])["value"]
arm_sd = baseline.groupby(level="group").std()

print("\nCLAIM 11: BASELINE HEADACHE FREQUENCY (planning values: mean 4 days/month, SD 2.4)")
print(pd.DataFrame({"mean": baseline.groupby(level="group").mean(), "sd": arm_sd}).round(4).to_string())
check("Pooled mean", baseline.mean(), 5.64, 2)
check("Smallest arm SD", arm_sd.min(), 0.90, 2)
check("Largest arm SD", arm_sd.max(), 1.25, 2)

print(f"\nAudit values reproduced: {sum(checks)}/{len(checks)}")


# Text (checked in the article, not computed here):
# 'We anticipated that the participants would have a headache frequency of 4 days/month ... an assumed
# standard deviation of 2.4 indicated 24 participants per group. To account for the multiple comparisons
# in this three-arm trial and to allow for 10% loss to follow-up, this was increased to 33/group' (p. 226);
# no comparison family, adjusted alpha or rounding rule is stated.

# Result:
# The stated inputs give 23.6, i.e. 24 per group. Of the six scenarios above, only the two-comparison
# Bonferroni alpha of 0.025 (28.7, i.e. 29 per group) with n / 0.9 for 10% loss gives the reported 33;
# three comparisons give 32 before loss, 10% loss alone gives 27, and n x 1.1 turns 29 into 32.
# The observed baseline mean is 5.64 days (planned 4) and the arm SDs are 0.90 to 1.25 (planned 2.4).
# All 12 audit values are reproduced.
