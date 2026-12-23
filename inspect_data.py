import pandas as pd

# Load datasets
cardio = pd.read_csv("data/cardiovascular.csv")
lung = pd.read_csv("data/lung_disease.csv")

# Inspect cardiovascular dataset
print("\n========== CARDIOVASCULAR DATASET ==========")
print("Shape:", cardio.shape)
print("\nColumns:")
print(cardio.columns.tolist())
print("\nFirst five rows:")
print(cardio.head())
print("\nMissing values:")
print(cardio.isnull().sum())

# Inspect lung dataset
print("\n========== LUNG DISEASE DATASET ==========")
print("Shape:", lung.shape)
print("\nColumns:")
print(lung.columns.tolist())
print("\nFirst five rows:")
print(lung.head())
print("\nMissing values:")
print(lung.isnull().sum())
# Check duplicates
print("\nCARDIOVASCULAR DUPLICATES:")
print(cardio.duplicated().sum())

print("\nLUNG DATASET DUPLICATES:")
print(lung.duplicated().sum())


# Cardiovascular target distribution
print("\nCARDIOVASCULAR TARGET DISTRIBUTION:")
print(cardio["cardio"].value_counts())


# Lung disease categories
print("\nLUNG DISEASE CATEGORY DISTRIBUTION:")
print(lung["Disease Type"].value_counts(dropna=False))


# Lung recovery distribution
print("\nLUNG RECOVERY DISTRIBUTION:")
print(lung["Recovered"].value_counts(dropna=False))
print("\n===== CARDIOVASCULAR TARGET =====")
print(cardio["cardio"].value_counts(dropna=False))
print("\nPercentages:")
print(cardio["cardio"].value_counts(normalize=True) * 100)

print("\n===== LUNG DISEASE CATEGORIES =====")
print(lung["Disease Type"].value_counts(dropna=False))
print("\nPercentages:")
print(lung["Disease Type"].value_counts(normalize=True) * 100)

print("\n===== LUNG RECOVERY =====")
print(lung["Recovered"].value_counts(dropna=False))

print("\n===== LUNG MISSING VALUE PATTERN =====")
print(lung.isnull().sum(axis=1).value_counts().sort_index())

print("\n===== LUNG DUPLICATES =====")
print("Exact duplicate rows:", lung.duplicated().sum())
print("\n===== MISSING DISEASE LABELS =====")
print("Missing Disease Type:",
      lung["Disease Type"].isnull().sum())

print("\n===== MISSING VALUES BY COLUMN =====")
print(lung.isnull().sum())

print("\n===== RECORDS WITH MISSING DISEASE LABELS =====")
print(lung[lung["Disease Type"].isnull()].head(10))

print("\n===== DUPLICATE RECORDS =====")
duplicates = lung[lung.duplicated(keep=False)]
print(duplicates.head(15))