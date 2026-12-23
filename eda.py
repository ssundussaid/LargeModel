import pandas as pd
import matplotlib.pyplot as plt

# Load both cleaned datasets
lung = pd.read_csv("data/lung_model_data.csv")
cardio = pd.read_csv("data/cardiovascular.csv")

# ==================================
# 1. LUNG DATASET
# ==================================

print("\n===== LUNG DATASET =====")

print("\nDataset shape:")
print(lung.shape)

print("\nDisease distribution:")
print(lung["Disease Type"].value_counts())

print("\nDisease percentages:")
print(lung["Disease Type"].value_counts(normalize=True) * 100)

print("\nAge statistics:")
print(lung["Age"].describe())

print("\nLung capacity statistics:")
print(lung["Lung Capacity"].describe())

print("\nSmoking status:")
print(lung["Smoking Status"].value_counts())

# Plot disease categories
lung["Disease Type"].value_counts().plot(kind="bar")
plt.title("Distribution of Lung Disease Categories")
plt.xlabel("Disease")
plt.ylabel("Number of records")
plt.tight_layout()
plt.show()

# Plot age distribution
lung["Age"].hist(bins=20)
plt.title("Age Distribution - Lung Dataset")
plt.xlabel("Age")
plt.ylabel("Number of records")
plt.tight_layout()
plt.show()


# ==================================
# 2. CARDIOVASCULAR DATASET
# ==================================

print("\n===== CARDIOVASCULAR DATASET =====")

print("\nDataset shape:")
print(cardio.shape)

# Convert age from days into years
cardio["age_years"] = cardio["age"] / 365.25

print("\nCardiovascular target distribution:")
print(cardio["cardio"].value_counts())

print("\nTarget percentages:")
print(cardio["cardio"].value_counts(normalize=True) * 100)

print("\nAge statistics:")
print(cardio["age_years"].describe())

print("\nCholesterol distribution:")
print(cardio["cholesterol"].value_counts())

print("\nSmoking distribution:")
print(cardio["smoke"].value_counts())

# Plot cardiovascular target
cardio["cardio"].value_counts().sort_index().plot(kind="bar")
plt.title("Cardiovascular Disease Distribution")
plt.xlabel("Cardiovascular disease (0 = No, 1 = Yes)")
plt.ylabel("Number of records")
plt.tight_layout()
plt.show()

# Plot age distribution
cardio["age_years"].hist(bins=20)
plt.title("Age Distribution - Cardiovascular Dataset")
plt.xlabel("Age (years)")
plt.ylabel("Number of records")
plt.tight_layout()
plt.show()
print("\nGENDER DISTRIBUTION")
print(cardio["gender"].value_counts())

print("\nBLOOD PRESSURE STATISTICS")
print(cardio[["ap_hi", "ap_lo"]].describe())

print("\nHEIGHT AND WEIGHT STATISTICS")
print(cardio[["height", "weight"]].describe())

print("\nINVALID BLOOD PRESSURE RECORDS")
print("Systolic <= diastolic:",
      (cardio["ap_hi"] <= cardio["ap_lo"]).sum())

print("Non-positive systolic:",
      (cardio["ap_hi"] <= 0).sum())

print("Non-positive diastolic:",
      (cardio["ap_lo"] <= 0).sum())
      # Count unique records with invalid blood pressure
invalid_bp = (
    (cardio["ap_hi"] <= cardio["ap_lo"]) |
    (cardio["ap_hi"] <= 0) |
    (cardio["ap_lo"] <= 0)
)

print("\nUNIQUE INVALID BLOOD PRESSURE RECORDS")
print(invalid_bp.sum())

# Investigate unusual height and weight
print("\nHEIGHT BELOW 120 CM")
print((cardio["height"] < 120).sum())

print("\nHEIGHT ABOVE 220 CM")
print((cardio["height"] > 220).sum())

print("\nWEIGHT BELOW 30 KG")
print((cardio["weight"] < 30).sum())

# Show some invalid blood pressure examples
print("\nEXAMPLES OF INVALID BLOOD PRESSURE")
print(cardio.loc[
    invalid_bp, ["age_years", "gender", "ap_hi", "ap_lo"]
].head(10))