import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/bergen_ml/auc_improvement.csv")

targets = {
    "COPD_control": "COPD",
    "sign_CACS": "Calcium",
    "cor_stenosis": "Stenosis",
}
models = {
    "Logistic_Regression": "Logistic Regression",
    "Random_Forest": "Random Forest",
}

# Order: COPD, calcium, stenosis
df["order"] = df["Target"].map({name: i for i, name in enumerate(targets)})
df = df.sort_values(["order", "Model"])

labels = df["Target"].map(targets) + ", " + df["Model"].map(models)
colors = ["steelblue" if x >= 0 else "indianred" for x in df["mean"]]

plt.rcParams.update({"font.size": 15})
plt.figure(figsize=(10, 5.5))
plt.barh(labels, df["mean"], xerr=df["std"], color=colors, capsize=5)
plt.gca().invert_yaxis()  # first row at the top
plt.axvline(0, linestyle="--", color="grey")
plt.xlabel("Change in mean ROC-AUC (extended − baseline)")
plt.title("Effect of adding cross-organ measurements")
plt.tight_layout()
plt.savefig("results/bergen_ml/auc_gain_comparison.png", dpi=300)
plt.close()
)

plt.close()
