import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Load the cleaned dataset
df = pd.read_csv("data/bergen_cleaned.csv")

output = Path("results/bergen_eda")
output.mkdir(parents=True, exist_ok=True)

print("Dataset shape:", df.shape)

# 2. Disease prevalence
targets = [
    "COPD_control",
    "sign_CACS",
    "cor_stenosis"
]

labels = {
    "COPD_control": "COPD",
    "sign_CACS": "Elevated calcium score",
    "cor_stenosis": "Coronary stenosis"
}

prevalence = pd.DataFrame({
    "Positive": df[targets].sum(),
    "Available": df[targets].count(),
    "Missing": df[targets].isna().sum(),
    "Prevalence_Percentage": df[targets].mean() * 100
})

print("\nDisease Prevalence:")
print(prevalence.round(2))

prevalence.to_csv(output / "disease_prevalence.csv")

# 3. Disease prevalence graph
ax = prevalence["Prevalence_Percentage"].rename(
    index=labels
).plot(
    kind="bar",
    color=["steelblue", "indianred", "darkorange"]
)

ax.set_title("Disease prevalence")
ax.set_ylabel("Percentage of observed cases (%)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(output / "disease_prevalence.png", dpi=300)
plt.close()

# 4. Heart and lung relationships
comparisons = [
    ("COPD_control", "sign_CACS"),
    ("COPD_control", "cor_stenosis"),
    ("sign_CACS", "COPD_control"),
    ("cor_stenosis", "COPD_control")
]

summary = []

for predictor, target in comparisons:

    data = df[[predictor, target]].dropna()

    counts = pd.crosstab(
        data[predictor],
        data[target]
    ).reindex(
        index=[0, 1],
        columns=[0, 1],
        fill_value=0
    )

    rates = (
        counts[1] / counts.sum(axis=1) * 100
    )

    print(f"\n{predictor} vs {target}")
    print(counts)
    print("Positive case percentages:")
    print(rates.round(2))

    counts.to_csv(
        output / f"{predictor}_vs_{target}.csv"
    )

    for group in [0, 1]:
        summary.append({
            "Grouping_variable": predictor,
            "Target": target,
            "Group": group,
            "Sample_size": counts.loc[group].sum(),
            "Positive_cases": counts.loc[group, 1],
            "Prevalence": rates.loc[group]
        })

    ax = rates.plot(
        kind="bar",
        color=["steelblue", "indianred"]
    )

    ax.set_xticklabels(
        ["Negative group", "Positive group"],
        rotation=0
    )

    ax.set_title(
        f"{labels[target]} by {labels[predictor]} status"
    )

    ax.set_ylabel("Prevalence (%)")
    plt.tight_layout()

    plt.savefig(
        output / f"{predictor}_vs_{target}.png",
        dpi=300
    )

    plt.close()

pd.DataFrame(summary).to_csv(
    output / "heart_lung_comparisons.csv",
    index=False
)

# 5. Risk factors and COPD prevalence
risk_factors = [
    "sex",
    "age_cat2",
    "bodycomp",
    "smok_habits",
    "diabetes",
    "crp_cat"
]

for variable in risk_factors:

    result = df.groupby(variable)["COPD_control"].agg(
        ["count", "sum", "mean"]
    )

    result.columns = [
        "Sample_size",
        "COPD_cases",
        "COPD_prevalence"
    ]

    result["COPD_prevalence"] *= 100

    print(f"\nCOPD by {variable}:")
    print(result.round(2))

    result.to_csv(
        output / f"COPD_by_{variable}.csv"
    )

    ax = result["COPD_prevalence"].plot(
        kind="bar",
        color="steelblue"
    )

    ax.set_ylabel("COPD prevalence (%)")
    ax.set_title(f"COPD prevalence by {variable}")
    plt.xticks(rotation=25)
    plt.tight_layout()

    plt.savefig(
        output / f"COPD_by_{variable}.png",
        dpi=300
    )

    plt.close()

# 6. Numerical variables by COPD status
numeric_variables = [
    "packyrs_10",
    "wholelung950"
]

for variable in numeric_variables:

    print(f"\n{variable} by COPD status:")
    print(
        df.groupby("COPD_control")[variable].describe()
    )

    df.boxplot(
        column=variable,
        by="COPD_control",
        grid=False
    )

    plt.suptitle("")
    plt.title(f"{variable} by COPD status")
    plt.xlabel("COPD status (0 = No, 1 = Yes)")
    plt.ylabel(variable)
    plt.tight_layout()

    plt.savefig(
        output / f"{variable}_boxplot.png",
        dpi=300
    )

    plt.close()

# 7. Missing values visualisation
missing = df.isna().mean() * 100

ax = missing.sort_values().plot(
    kind="barh",
    color="coral"
)

ax.set_title("Missing data by variable")
ax.set_xlabel("Missing values (%)")
plt.tight_layout()

plt.savefig(
    output / "missing_data.png",
    dpi=300
)

plt.close()

print("\nExploratory data analysis completed!")
print("Results and graphs saved to:", output)