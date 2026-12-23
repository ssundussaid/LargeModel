import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "results/bergen_ml/auc_improvement.csv"
)

labels = df["Target"] + " - " + df["Model"]

colors = [
    "steelblue" if x >= 0 else "indianred"
    for x in df["mean"]
]

plt.figure(figsize=(10, 5))

plt.barh(
    labels,
    df["mean"],
    xerr=df["std"],
    color=colors,
    capsize=4
)

plt.axvline(0, linestyle="--", color="grey")
plt.xlabel("Mean ROC-AUC improvement")
plt.title("Predictive Value of Added Cardiopulmonary Indicators")
plt.tight_layout()

plt.savefig(
    "results/bergen_ml/auc_gain_comparison.png",
    dpi=300
)

plt.close()