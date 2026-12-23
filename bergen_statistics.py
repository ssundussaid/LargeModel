from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

from scipy.stats import fisher_exact
from statsmodels.stats.contingency_tables import Table2x2

# Load the cleaned dataset
df = pd.read_csv("data/bergen_cleaned.csv")

output = Path("results/bergen_statistics")
output.mkdir(parents=True, exist_ok=True)

targets = {
    "sign_CACS": "Elevated calcium score",
    "cor_stenosis": "Coronary stenosis"
}

results = []

# Perform statistical analysis
for target, label in targets.items():

    print(f"\nAnalysis: COPD vs {label}")

    # 1. Unadjusted association
    data = df[["COPD_control", target]].dropna()

    table = pd.crosstab(
        data["COPD_control"],
        data[target]
    ).reindex(
        index=[0, 1],
        columns=[0, 1],
        fill_value=0
    )

    print("\nContingency table:")
    print(table)

    odds_ratio, p_value = fisher_exact(table)

    ci_low, ci_high = Table2x2(
        table.to_numpy()
    ).oddsratio_confint()

    print("Unadjusted OR:", odds_ratio)
    print("95% CI:", ci_low, ci_high)
    print("Fisher's exact p-value:", p_value)

    results.append({
        "Outcome": label,
        "Model": "Unadjusted",
        "Sample_size": len(data),
        "Positive_cases": int(data[target].sum()),
        "Odds_ratio": odds_ratio,
        "CI_lower": ci_low,
        "CI_upper": ci_high,
        "P_value": p_value
    })

    # 2. Select complete observations for regression
    adjusted_data = df[
        [
            target,
            "COPD_control",
            "age_cat2",
            "sex",
            "packyrs_10",
            "diabetes"
        ]
    ].dropna()

    # Compare models using identical observations
    formulas = {
        "Unadjusted complete cases":
            f"{target} ~ COPD_control",

        "Adjusted":
            f"{target} ~ COPD_control + "
            "C(age_cat2) + C(sex) + "
            "packyrs_10 + diabetes"
    }

    # 3. Logistic regression
    for model_name, formula in formulas.items():

        model = smf.logit(
            formula,
            data=adjusted_data
        ).fit(disp=False)

        if not model.mle_retvals["converged"]:
            print("Warning: model did not converge")

        coefficient = model.params["COPD_control"]
        ci = model.conf_int().loc["COPD_control"]

        results.append({
            "Outcome": label,
            "Model": model_name,
            "Sample_size": len(adjusted_data),
            "Positive_cases": int(
                adjusted_data[target].sum()
            ),
            "Odds_ratio": np.exp(coefficient),
            "CI_lower": np.exp(ci.iloc[0]),
            "CI_upper": np.exp(ci.iloc[1]),
            "P_value": model.pvalues["COPD_control"]
        })

        print(f"\n{model_name} regression:")
        print(model.summary())

# 4. Save statistical results
results = pd.DataFrame(results)

results.to_csv(
    output / "statistical_results.csv",
    index=False
)

print("\nFinal Statistical Results:")
print(results.round(4).to_string(index=False))

# 5. Forest plot of adjusted odds ratios
adjusted = results[
    results["Model"] == "Adjusted"
]

fig, ax = plt.subplots(figsize=(8, 4))

ax.errorbar(
    adjusted["Odds_ratio"],
    adjusted["Outcome"],
    xerr=[
        adjusted["Odds_ratio"] - adjusted["CI_lower"],
        adjusted["CI_upper"] - adjusted["Odds_ratio"]
    ],
    fmt="o",
    color="steelblue",
    capsize=5
)

ax.axvline(1, linestyle="--", color="grey")
ax.set_xscale("log")
ax.set_xlabel("Adjusted odds ratio (95% CI)")
ax.set_title("Association between COPD and cardiovascular outcomes")

plt.tight_layout()
plt.savefig(output / "adjusted_odds_ratios.png", dpi=300)
plt.close()

print("\nStatistical analysis completed!")