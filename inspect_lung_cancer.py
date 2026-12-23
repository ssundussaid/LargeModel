import pandas as pd

df = pd.read_csv("data/lung_cancer.csv")

print("\n--- DATA TYPES ---")
for column in df.columns:
    print(f"{column}: {df[column].dtype}")

print("\n--- CANCER STATUS COUNTS ---")
print(df["Cancer_Status"].value_counts(dropna=False))

print("\n--- CANCER STATUS PERCENTAGES ---")
print(
    (df["Cancer_Status"].value_counts(normalize=True, dropna=False) * 100)
    .round(2)
)

print("\n--- UNIQUE VALUES ---")
for column in df.columns:
    print(f"{column}: {df[column].nunique()} unique values")

print("\n--- DUPLICATE PATIENT IDs ---")
print(df["Patient_ID"].duplicated().sum())

print("\n--- DUPLICATE ROWS ---")
print(df.duplicated().sum())

print("\n--- NUMERICAL SUMMARY ---")
print(df.describe().round(2).to_string())

print("\n--- SAMPLE ROWS ---")
print(df[["Patient_ID", "Cancer_Status"]].head(20).to_string(index=False))

print("\n--- CANCER STATUS MAPPING ---")
print(df.groupby("Cancer_Status").agg(
    count=("Patient_ID", "count"),
    mean_age=("Age", "mean"),
    mean_tumor_size=("Tumor_Size_mm", "mean")
).round(2))
print("\n--- BLOOD PRESSURE BY CANCER STATUS ---")

print(
    df.groupby("Cancer_Status")["Blood_Pressure"]
    .agg(["count", "mean", "median", "std", "min", "max"])
    .round(2)
)

print("\n--- BLOOD PRESSURE OVERALL ---")

print(df["Blood_Pressure"].describe().round(2))

print("\n--- BLOOD PRESSURE AND CANCER STATUS CORRELATION ---")

print(
    df.groupby("Cancer_Status")["Blood_Pressure"]
    .mean()
    .round(2)
)