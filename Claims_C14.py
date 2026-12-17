import hashlib
import os
import struct
import numpy as np
import pandas as pd
import xlrd
from xlrd import compdoc

data = pd.read_parquet("Claims_Data_clean.parquet")
deposit = "1-s2.0-S1836955324000572-mmc1.xls"
audited_sha256 = "da68312577141b35ad9886cac5c93d8ae31e70afd94b7209bc14eeb15ba0cba3"  # audit, Data and Code Availability
byline = ["Satpute", "Bedekar", "Hall"]
checks = []


def check(label, observed, audit):
    reproduced = bool(observed == audit)
    checks.append(reproduced)
    print(f"{label}: {observed} | audit: {audit} | reproduced: {reproduced}")


def populated(value):
    return bool(value and value.strip())


# Disclosure check: counts, lengths and true/false only; no field value or participant row is printed.
quiet = open(os.devnull, "w")
with open(deposit, "rb") as file:
    content = file.read()
document = compdoc.CompDoc(content, logfile=quiet)

print("\nCLAIM 14: FILE")
print(f"SHA-256 equals the hash of the audited file: {hashlib.sha256(content).hexdigest() == audited_sha256}")


# 1. Name-type fields in the embedded document properties
def property_strings(stream):
    # First section of an OLE property set; string properties (VT_LPSTR) by property id
    section = struct.unpack_from("<I", stream, 44)[0]
    count = struct.unpack_from("<I", stream, section + 4)[0]
    strings = {}
    for k in range(count):
        pid, offset = struct.unpack_from("<II", stream, section + 8 + 8 * k)
        if struct.unpack_from("<I", stream, section + offset)[0] == 30:
            length = struct.unpack_from("<I", stream, section + offset + 4)[0]
            start = section + offset + 8
            strings[pid] = stream[start:start + max(length - 1, 0)].replace(b"\x00", b"").decode("latin-1")
    return strings


summary = property_strings(document.get_named_stream("\x05SummaryInformation"))
document_summary = property_strings(document.get_named_stream("\x05DocumentSummaryInformation"))
author = summary.get(4, "")
last_saved_by = summary.get(8, "")
organisation = document_summary.get(15, "")

print("\nCLAIM 14: EMBEDDED DOCUMENT PROPERTIES")
check("Author populated", populated(author), True)
check("Last-saved-by populated", populated(last_saved_by), True)
check("Organisation populated", populated(organisation), True)


# 2. WRITEACCESS records (BIFF8 record type 0x005C) in the Workbook stream
workbook = document.get_named_stream("Workbook")
records = []
position = 0
while position + 4 <= len(workbook):
    record_type, length = struct.unpack_from("<HH", workbook, position)
    if record_type == 0x005C:
        records.append((workbook[position + 4:position + 4 + length],
                        workbook[position + 4 + length:position + 6 + length]))
    position += 4 + length

print("\nCLAIM 14: WRITE-ACCESS USER RECORD")
check("Write-access records", len(records), 1)
record, next_record = records[0]
characters = struct.unpack_from("<H", record, 0)[0]
wide = bool(record[2] & 1)
encoding = "utf-16-le" if wide else "latin-1"
name_bytes = record[3:3 + characters * (2 if wide else 1)]
name = name_bytes.decode(encoding)
padding = record[3 + len(name_bytes):].decode(encoding, errors="replace")
check("Write-access record populated", populated(name), True)
print(f"Same user name as read by xlrd: "
      f"{xlrd.open_workbook(file_contents=content, on_demand=True, logfile=quiet).user_name == name}")
check("Write-access name equals last-saved-by", name.strip() == last_saved_by.strip(), True)
print(f"Record length: {len(record)} | name length: {len(name)} | last-saved-by length: {len(last_saved_by)}")
print(f"Padding after the name is all spaces (required by the audit's parser): {set(padding) <= {' '}}")
print(f"Followed by a CODEPAGE record (0x0042): {struct.unpack_from('<H', next_record)[0] == 0x0042}")
remainder = last_saved_by[len(name):]
overwritten = len(remainder) > 0 and padding.startswith(remainder) and set(padding[len(remainder):]) <= {" "}
print(f"Padding continues the last-saved-by field after its first {len(name)} characters "
      f"(a shorter name written over a copy of last-saved-by): {overwritten}")
check("Byline surname in author, last-saved-by, organisation or write-access name",
      any(surname in field for surname in byline for field in [author, last_saved_by, organisation, name]), False)


# 3. Participant-level content of sheet 'Individual outcome data'
sheet = xlrd.open_workbook(file_contents=content, logfile=quiet).sheet_by_name("Individual outcome data")
raw = pd.read_excel(deposit, sheet_name="Individual outcome data", header=None, engine="xlrd")
header = " ".join(str(value).strip() for value in raw.iloc[:2].to_numpy().ravel() if pd.notna(value)).lower()
outcome_cells = pd.Series(raw.iloc[3:, 2:].to_numpy().ravel())
numeric_cells = pd.to_numeric(outcome_cells, errors="coerce")
cell_types = [sheet.cell_type(r, c) for r in range(sheet.nrows) for c in range(sheet.ncols)]

print("\nCLAIM 14: DATA SHEET")
check("Participant rows", len(raw) - 3, 99)
check("Subject number equals row order", bool((raw.iloc[3:, 0].astype(int).to_numpy() == np.arange(1, 100)).all()), True)
print(f"Arm labels: {sorted(raw.iloc[3:, 1].astype(str).str.strip().unique())}")
identifier_terms = ["name", "birth", "date", "e-mail", "email", "phone", "address", "age", "sex", "gender"]
check("Identifier-like header terms", sum(term in header for term in identifier_terms), 0)
check("Non-numeric outcome cells", int((outcome_cells.notna() & numeric_cells.isna()).sum()), 0)
print(f"Date-formatted cells: {sum(cell_type == xlrd.XL_CELL_DATE for cell_type in cell_types)}")
print(f"Text cells outside the three header rows and the Group column: "
      f"{sum(sheet.cell_type(r, c) == xlrd.XL_CELL_TEXT for r in range(3, sheet.nrows) for c in range(sheet.ncols) if c != 1)}")

print(f"\nAudit values reproduced: {sum(checks)}/{len(checks)}")


# Text (checked in the article, not computed here):
# The article contains no 'anonymi...' wording; its only consent statement is that 'All participants gave
# written informed consent before data collection began' (p. 232), with nothing on public release.

# Result (re-downloaded workbook, SHA-256 equal to the audit's value):
# Author, last-saved-by and organisation are populated, and none contains a byline surname. The single
# write-access record is populated and repeats last-saved-by. The data sheet holds 99 rows numbered in row
# order, an arm label and numeric outcomes only: no identifier-like headers, dates or free text.
# All 11 audit values are reproduced.
# An earlier local copy had been altered after download (a shorter name written over the write-access record,
# whose remaining bytes continued last-saved-by); on that copy the hash differed and 10 of 11 values reproduced.
