import numpy as np
import pandas as pd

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


# Header rows of the deposited workbook, as in Claims_data_cleaning.py:
# row 1 measure, row 2 unit or range, row 3 visit; one block of four visit columns per measure
raw = pd.read_excel(
    "1-s2.0-S1836955324000572-mmc1.xls",
    sheet_name="Individual outcome data",
    header=None,
    engine="xlrd"
)
header = pd.DataFrame({
    "measure": raw.iloc[0, 2::4].str.strip().to_numpy(),
    "label": raw.iloc[1, 2::4].to_numpy()
})

print("\nCLAIM 7: WORKBOOK HEADER LABELS")
print(header.to_string(index=False))


# 1. Headache intensity scale
intensity_label = header.loc[header["measure"] == "Headache intensity", "label"].item()
intensity = data.xs("Headache intensity", level="variable")["value"].dropna()

print("\nCLAIM 7: HEADACHE INTENSITY")
check("Workbook label is (0 to 68)", intensity_label == "(0 to 68)", True)
check("Observed maximum", intensity.max(), 8, 1)
print(f"Observed minimum: {intensity.min()} | values: {len(intensity)}")
print(f"All values within the article's 0 to 10 scale: {intensity.between(0, 10).all()}")


# 2. Pressure pain threshold units
ppt = header.loc[header["measure"].str.startswith("PPT")]
ppt_values = data.loc[
    data.index.get_level_values("variable").str.startswith("PPT"), "value"
].dropna()

print("\nCLAIM 7: PRESSURE PAIN THRESHOLDS")
check("Labels in kg/m", int(ppt["label"].str.contains("kg/m", regex=False).sum()), 4)
print(f"Labels in kg/cm: {int(ppt['label'].str.contains('kg/cm', regex=False).sum())}")
print(f"Values: {len(ppt_values)}")
check("Minimum", ppt_values.min(), 0.34, 2)
check("Maximum", ppt_values.max(), 8.9, 1)
print("Median by site (all arms and visits):")
print(
    ppt_values.groupby(level="variable").median().round(2).to_string()
)
# Table 6 prints these sites in kg/cm2 with medians of 1.2 to 6.9 (p. 231), and Claims_C6.py
# reproduces 57 of its 60 cells from the deposited values without rescaling.


# 3. Spelling of zygapophyseal
print("\nCLAIM 7: MEASURE NAMES")
check("Workbook spells 'zygapophaseal'", bool(header["measure"].str.contains("zygapophaseal").any()), True)
print(f"Workbook spells 'zygapophyseal': {bool(header['measure'].str.contains('zygapophyseal').any())}")


# 4. Headache-day counts
frequency = data.xs("Headache frequency", level="variable")["value"].dropna()
non_integer = frequency[(frequency - frequency.round()).abs() > 1e-9]

print("\nCLAIM 7: HEADACHE FREQUENCY (days/month)")
check("Values", len(frequency), 378)
check("Non-integer values", len(non_integer), 1)
print("Non-integer value by arm and visit:")
print(non_integer.reset_index()[["group", "week", "value"]].to_string(index=False))

print(f"\nAudit values reproduced: {sum(checks)}/{len(checks)}")


# Text (checked in the article, not computed here):
# Intensity 'from 0 (no pain) to 10 (worst imaginable pain)' (Methods, p. 226) and
# 'Headache intensity (0 to 10)' (Table 2, p. 229); pressure pain thresholds in 'kg/cm2' (Table 6, p. 231);
# the article spells 'zygapophyseal' (Tables 6 and 7, p. 231).

# Result:
# The workbook labels headache intensity (0 to 68) although all 378 values lie between 0 and 8, labels the
# four PPT sites (kg/m²) while the values (0.34 to 8.9) are on the kg/cm2 scale of Table 6, and spells
# 'zygapophaseal'. One of 378 headache-day counts is not an integer (5.06, Ex, week 4).
# All 8 audit values are reproduced.
