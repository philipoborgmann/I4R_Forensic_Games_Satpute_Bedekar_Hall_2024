import os
import re
import numpy as np
import pandas as pd
from scipy.stats import multinomial
from xlrd import compdoc

data = pd.read_parquet("Claims_Data_clean.parquet")
deposit = "1-s2.0-S1836955324000572-mmc1.xls"
checks = []


def half_up(x, digits=0):
    # Halves rounded away from zero, as in the printed tables (round() rounds halves to even)
    return np.sign(x) * np.floor(np.abs(x) * 10**digits + 0.5 + 1e-9) / 10**digits


def check(label, observed, audit, digits=None):
    if digits is None:
        reproduced = bool(observed == audit)
        shown = observed
    else:
        reproduced = bool(np.isclose(half_up(observed, digits), audit, rtol=0, atol=1e-12))
        shown = f"{observed:.6g}"
    checks.append(reproduced)
    print(f"{label}: {shown} | audit: {audit} | reproduced: {reproduced}")


def cell_text(frame):
    return [str(value).strip() for value in frame.to_numpy().ravel() if pd.notna(value)]


# 1. What the deposit holds: the eAddendum workbook (Table 8), the only supplementary file the article names
sheets = pd.read_excel(deposit, sheet_name=None, header=None, engine="xlrd")
raw = sheets["Individual outcome data"]
with open(deposit, "rb") as file, open(os.devnull, "w") as quiet:
    streams = [entry.name for entry in compdoc.CompDoc(file.read(), logfile=quiet).dirlist]

print("\nCLAIM 12: DEPOSITED WORKBOOK")
check("Format", deposit.rsplit(".", 1)[1], "xls")
check("Sheets", len(sheets), 2)
print(f"Sheet names: {list(sheets)}")
check("Columns on the data sheet", raw.shape[1], 46)
print(f"Participant rows: {raw.shape[0] - 3}")
print(f"Storage streams: {[name.encode('unicode_escape').decode() for name in streams]}")
check("Code streams (VBA macros) in the workbook", sum("VBA" in name.upper() for name in streams), 0)

title = cell_text(sheets["Title page"])
print("\nTitle page text:")
print("\n".join(title))
title_text = " ".join(title)
check("Reuse or licence statement on the title page",
      bool(re.search("licen|reuse|CC BY|creative commons", title_text, flags=re.IGNORECASE)), False)
print(f"Copyright notice on the title page: {'copyright' in title_text.lower()}")


# 2. Column inventory: subject number, arm and 11 outcome measures at 4 visits
measure_row = raw.iloc[0].ffill().astype(str).str.strip()
header = " ".join(cell_text(raw.iloc[:2])).lower()

print("\nCLAIM 12: COLUMNS")
print(f"Identifier columns: {cell_text(raw.iloc[0, :2])}")
print(pd.DataFrame({
    "measure": raw.iloc[0, 2::4].str.strip().to_numpy(),
    "label": raw.iloc[1, 2::4].to_numpy(),
    "columns": [int((measure_row == name.strip()).sum()) for name in raw.iloc[0, 2::4]]
}).to_string(index=False))
print(f"Visits per measure: {cell_text(raw.iloc[2, 2:6])}")

keyword_sets = {
    "Table 1 covariates (age, sex, height, weight, occupation, CGH duration)":
        ["age", "sex", "gender", "height", "weight", "occupation", "duration of cgh"],
    "blinding responses": ["blind", "belief", "manual therapy procedure"],
    "side or aggregation of bilateral measures": ["left", "right", "side", "mean of", "average"],
}
for name, keywords in keyword_sets.items():
    check(f"Header terms for {name}", sum(keyword in header for keyword in keywords), 0)
extra = ["random", "allocat", "envelope", "session", "attend", "adherence", "technique", "adverse", "harm"]
print(f"Header terms for allocation, sessions, adherence or adverse events: {sum(keyword in header for keyword in extra)}")

check("Flexion rotation test columns", int((measure_row == "Flexion rotation test").sum()), 4)
check("Upper trapezius PPT columns", int((measure_row == "PPT upper trapezius muscle area").sum()), 4)


# 3. Subject numbers, arm order and group sizes
subjects = raw.iloc[3:, 0].astype(int).to_numpy()
arms = raw.iloc[3:, 1].astype(str).str.strip()
blocks = arms.ne(arms.shift()).cumsum()

print("\nCLAIM 12: SUBJECT NUMBERS AND ARMS")
check("Subject number equals row order (1 to 99)", bool((subjects == np.arange(1, 100)).all()), True)
check("Group sizes", "/".join(str(n) for n in arms.value_counts().sort_index()), "33/33/33")
check("Arm blocks in row order", int(blocks.nunique()), 3)
print(f"Block order: {[(arm, int(size)) for arm, size in arms.groupby(blocks).agg(['first', 'size']).to_numpy()]}")
cleaned = set(zip(data.index.get_level_values("subject"), data.index.get_level_values("group")))
print(f"Same subjects and arms as Claims_Data_clean.parquet: {set(zip(subjects, arms)) == cleaned}")


# 4. Probability of exactly 33/33/33 under independent equal-probability assignment of 99 participants
probability = multinomial.pmf([33, 33, 33], n=99, p=[1 / 3] * 3)

print("\nCLAIM 12: EQUAL GROUP SIZES")
check("P(33/33/33)", probability, 0.0083, 4)

print(f"\nAudit values reproduced: {sum(checks)}/{len(checks)}")


# Text (checked in the article, not computed here):
# 'The random allocation list was computer-generated and concealed in sequentially numbered, sealed,
# opaque envelopes' (p. 225), with no statement on blocking or restriction to equal arms; analysis in
# 'SPSS software, version 26.0' (footnote, p. 232) with no syntax deposited; flexion rotation 'measured in
# degrees to both sides' and the upper trapezius threshold measured 'bilaterally' (p. 226); the eAddenda
# consist of Table 8 only (p. 232).

# Result:
# The deposit is one legacy .xls workbook (title page and data sheet, no macro streams); the title page
# carries a copyright notice but no reuse or licence statement. Its 46 columns hold the subject number,
# the arm and 11 outcome measures at 4 visits: no covariate, blinding, allocation, session, adherence or
# adverse-event fields, and one unlabelled value per visit for the bilateral flexion rotation and upper
# trapezius measures. Subject numbers 1 to 99 follow row order in three arm blocks (Ex, MMT+ex, Sham+ex).
# P(33/33/33) under independent equal-probability assignment is 0.0083.
# All 14 audit values are reproduced.
