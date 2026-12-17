import pandas as pd
from pathlib import Path


# 1. READ AND STRUCTURE INPUT DATA

directory = Path(__file__).resolve().parent

path = directory / "1-s2.0-S1836955324000572-mmc1.xls"

raw = pd.read_excel(
    path,
    sheet_name=1,
    header=None,
    engine="xlrd"
)

variables = raw.iloc[0, 2:].ffill().str.strip()
weeks = raw.iloc[2, 2:].str.strip()
weeks = weeks.str.extract(r"(\d+)", expand=False).astype(int)

records = []

for i in range(3, raw.shape[0]):

    subject = raw.iloc[i, 0]
    group = raw.iloc[i, 1].strip()

    for j in range(2, raw.shape[1]):

        variable = variables.iloc[j - 2]
        week = weeks.iloc[j - 2]
        value = raw.iloc[i, j]

        records.append(
            (subject, group, variable, week, value)
        )

data_main = pd.DataFrame(
    records,
    columns=["subject", "group", "variable", "week", "value"]
)

data_main["value"] = pd.to_numeric(data_main["value"])
data_main["subject"] = data_main["subject"].astype(int)

data_main = data_main.set_index(
    ["subject", "group", "variable", "week"]
).sort_index()

assert data_main.index.is_unique

assert set(data_main.index.get_level_values("week")) == {
    0, 4, 13, 26
}

assert set(data_main.index.get_level_values("group")) == {
    "MMT+ex", "Sham+ex", "Ex"
}


# 2. EXPORT CLEANED DATA

data_main.to_parquet(
    directory / "Claims_Data_clean.parquet",
    engine="pyarrow",
    index=True
)

print("\nDATA CLEANING COMPLETE")
print(data_main.head())
print(f"\nDataset shape: {data_main.shape}")
print("\nSaved as Claims_Data_clean.parquet")