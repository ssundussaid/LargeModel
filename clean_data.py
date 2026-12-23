import pandas as pd

# Load original datasets
lung = pd.read_csv("data/lung_disease.csv")
cardio = pd.read_csv("data/cardiovascular.csv")

# -------------------------------
# CLEAN LUNG DATASET
# -------------------------------

print("Original lung dataset:", lung.shape)

# Remove exact duplicate records
lung_clean = lung.drop_duplicates().copy()

print("After removing duplicates:", lung_clean.shape)

# Remove records without a disease label
lung_clean = lung_clean.dropna(subset=["Disease Type"]).copy()

print("After removing missing disease labels:",
      lung_clean.shape)

# Keep only variables appropriate for disease classification
lung_features = [
    "Age",
    "Gender",
    "Smoking Status",
    "Lung Capacity"
]

lung_target = "Disease Type"

lung_model_data = lung_clean[
    lung_features + [lung_target]
].copy()

# Save cleaned dataset
lung_model_data.to_csv(
    "data/lung_model_ready.csv",
    index=False
)

print("\nLUNG DATASET CLEANING COMPLETE")
print("Final shape:", lung_model_data.shape)
print("\nDisease distribution:")
print(lung_model_data["Disease Type"].value_counts())

print("\nRemaining missing values:")
print(lung_model_data.isnull().sum())


# -------------------------------
# CHECK CARDIOVASCULAR DATASET
# -------------------------------

print("\nCARDIOVASCULAR DATASET")
print("Shape:", cardio.shape)
print("Duplicates:", cardio.duplicated().sum())
print("Missing values:")
print(cardio.isnull().sum())

# Handle missing values in the lung dataset

# Fill numerical columns with their median
lung_model_data["Age"] = lung_model_data["Age"].fillna(
    lung_model_data["Age"].median()
)

lung_model_data["Lung Capacity"] = lung_model_data["Lung Capacity"].fillna(
    lung_model_data["Lung Capacity"].median()
)

# Fill categorical columns with their most common value
lung_model_data["Gender"] = lung_model_data["Gender"].fillna(
    lung_model_data["Gender"].mode()[0]
)

lung_model_data["Smoking Status"] = lung_model_data["Smoking Status"].fillna(
    lung_model_data["Smoking Status"].mode()[0]
)

# Check missing values again
print("\nMissing values after cleaning:")
print(lung_model_data.isnull().sum())

# Save cleaned dataset
lung_model_data.to_csv("data/lung_model_data.csv", index=False)