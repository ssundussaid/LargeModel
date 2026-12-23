from pathlib import Path

import pandas as pd
import numpy as np

# 1. Locate the dataset
files = [
    p for p in Path("data").iterdir()
    if "bergen" in p.name.lower()
    and p.suffix.lower() == ".txt"
]

if len(files) != 1:
    raise ValueError(
        f"Expected one Bergen text dataset, found: {files}"
    )

FILE = files[0]
print("Dataset found:", FILE)

# 2. Load the dataset
df = pd.read_csv(
    FILE,
    sep=None,
    engine="python",
    na_values=["."]
)

df.columns = df.columns.str.strip()

print("Original dataset shape:", df.shape)

# 3. Select relevant variables
risk_factors = [
    "sex",
    "age_cat2",
    "bodycomp",
    "smok_habits",
    "packyrs_10",
    "diabetes",
    "crp_cat"
]

lung_variables = [
    "COPD_control",
    "wholelung950",
    "resp_failure"
]

heart_variables = [
    "sign_CACS",
    "cor_stenosis"
]

columns = (
    risk_factors
    + lung_variables
    + heart_variables
)

df = df[columns].copy()

# 4. Handle missing and invalid values
df = df.replace([np.inf, -np.inf], np.nan)

# 5. Clean categorical variables
categorical_columns = [
    col for col in columns
    if col not in ["packyrs_10", "wholelung950"]
]

for col in categorical_columns:
    df[col] = (
        df[col]
        .astype("string")
        .str.strip()
        .str.lower()
    )

# 6. Validate numerical variables
for col in ["packyrs_10", "wholelung950"]:
    df[col] = pd.to_numeric(
        df[col],
        errors="raise"
    )

# 7. Encode binary variables
mapping = {
    "control": 0,
    "copd": 1,
    "no": 0,
    "yes": 1,
    "0": 0,
    "1": 1
}

binary_columns = [
    "COPD_control",
    "sign_CACS",
    "cor_stenosis",
    "resp_failure",
    "diabetes",
    "crp_cat"
]

for col in binary_columns:

    unknown = df.loc[
        df[col].notna() & ~df[col].isin(mapping),
        col
    ].unique()

    if len(unknown) > 0:
        raise ValueError(
            f"Unexpected labels in {col}: {unknown}"
        )

    df[col] = df[col].map(mapping)

# 8. Generate missing values report
missing_summary = pd.DataFrame({
    "Missing_Count": df.isna().sum(),
    "Missing_Percentage": df.isna().mean() * 100
})

print("\nMissing Values:")
print(missing_summary.round(2))

# 9. Check identical rows
print("\nIdentical rows:", df.duplicated().sum())

# 10. Examine target distributions
targets = [
    "COPD_control",
    "sign_CACS",
    "cor_stenosis"
]

for target in targets:
    print(f"\nTarget: {target}")
    print(df[target].value_counts(dropna=False))

# 11. Descriptive statistics
print("\nDescriptive Statistics:")
print(df.describe(include="all"))

# 12. Save the prepared dataset
df.to_csv(
    "data/bergen_cleaned.csv",
    index=False
)

missing_summary.to_csv(
    "data/bergen_missing_values.csv"
)

print("\nFinal dataset shape:", df.shape)
print("Data cleaning completed successfully!")