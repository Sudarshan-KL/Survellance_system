import re
import pandas as pd

# ==============================
# CONFIG
# ==============================

INPUT_FILE = "A-01_PCA_2011.xlsx"  # Use .xlsx if Excel file
OUTPUT_FILE = "karnataka_district_population_2011.csv"

# ==============================
# LOAD DATA (HANDLE MULTI-HEADER)
# ==============================

print("Loading census file...")

# If Excel file:
df = pd.read_excel(INPUT_FILE, header=[0, 1], sheet_name="Sheet1")  # Read first two rows as multi-level header

# If CSV instead, use:
# df = pd.read_csv(INPUT_FILE, header=[0,1])

# ==============================
# FLATTEN MULTI-LEVEL COLUMNS
# ==============================

df.columns = [
    "_".join([str(i).strip() for i in col if str(i) != "nan"]).lower()
    for col in df.columns
]

# Print columns once to inspect
print("Detected Columns:")
print(df.columns)


# ==============================
# RESOLVE IMPORTANT COLUMNS ROBUSTLY
# ==============================

def normalize_col(col_name: str) -> str:
    return re.sub(r"\s+", " ", col_name.replace("\n", " ").strip().lower())


def find_col(cols, *, contains=None, endswith=None, excludes=None):
    contains = contains or []
    excludes = excludes or []

    for col in cols:
        ncol = normalize_col(col)
        if contains and not all(token in ncol for token in contains):
            continue
        if endswith and not ncol.endswith(endswith):
            continue
        if excludes and any(token in ncol for token in excludes):
            continue
        return col
    return None


resolved_cols = {
    "state_code": find_col(df.columns, contains=["state", "code"]),
    "level": find_col(
        df.columns,
        contains=["india/ state/ union territory/ district/ sub-district"],
    ),
    "name": find_col(df.columns, endswith="_name"),
    "area_type": find_col(df.columns, contains=["total/", "urban"]),
    "population": find_col(df.columns, contains=["_population"], excludes=["population.1", "population.2"]),
}

missing = [std_name for std_name, actual_name in resolved_cols.items() if actual_name is None]
if missing:
    raise KeyError(
        f"Could not resolve required column(s): {missing}.\n"
        f"Available columns: {list(df.columns)}"
    )

print("Resolved columns:", resolved_cols)

# Rename to stable internal names.
df = df.rename(columns={v: k for k, v in resolved_cols.items()})

# Clean text fields
df["level"] = df["level"].astype(str).str.strip().str.upper()
df["area_type"] = df["area_type"].astype(str).str.strip().str.upper()
df["name"] = df["name"].astype(str).str.strip()

# Clean numeric columns
df["state_code"] = pd.to_numeric(df["state_code"], errors="coerce")

df["population"] = (
    df["population"]
    .astype(str)
    .str.replace(",", "", regex=False)
)

df["population"] = pd.to_numeric(df["population"], errors="coerce")

# ==============================
# FILTER KARNATAKA DISTRICTS
# ==============================

print("Filtering Karnataka district-level totals...")

df_karnataka = df[
    (df["state_code"] == 29) &   # Karnataka
    (df["level"] == "DISTRICT") &
    (df["area_type"] == "TOTAL")
]

# ==============================
# FINAL OUTPUT
# ==============================

df_final = df_karnataka[["name", "population"]].copy()

df_final = df_final.rename(columns={
    "name": "district",
    "population": "total_population"
})

df_final["district"] = df_final["district"].str.title()

df_final = df_final.sort_values("district").reset_index(drop=True)

df_final.to_csv(OUTPUT_FILE, index=False)

print("File saved:", OUTPUT_FILE)
print("Total Districts Found:", len(df_final))
print(df_final.head())
