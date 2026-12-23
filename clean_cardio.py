import pandas as pd

# Load cardiovascular dataset
cardio = pd.read_csv("data/cardiovascular.csv")

# Convert age from days to years
cardio["age_years"] = cardio["age"] / 365.25

# Identify invalid measurements
invalid_bp = (
    (cardio["ap_hi"] <= cardio["ap_lo"]) |
    (cardio["ap_hi"] <= 0) |
    (cardio["ap_lo"] <= 0)
)

invalid_height = (
    (cardio["height"] < 120) |
    (cardio["height"] > 220)
)

invalid_weight = cardio["weight"] < 30

# Combine all conditions
invalid_records = invalid_bp | invalid_height | invalid_weight

# Report cleaning results
print("Original records:", len(cardio))
print("Records removed:", invalid_records.sum())

# Remove invalid records
cardio_clean = cardio.loc[~invalid_records].copy()

print("Remaining records:", len(cardio_clean))

# Save cleaned dataset
cardio_clean.to_csv(
    "data/cardio_model_data.csv",
    index=False
)

print("\nCleaned dataset saved successfully.")
print("\nCLEANED DATASET SUMMARY")

print("\nDataset shape:")
print(cardio_clean.shape)

print("\nCardiovascular target distribution:")
print(cardio_clean["cardio"].value_counts())

print("\nTarget percentages:")
print(
    cardio_clean["cardio"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nMissing values:")
print(cardio_clean.isnull().sum().sum())