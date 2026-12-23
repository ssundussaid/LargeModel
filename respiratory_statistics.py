import pandas as pd
from scipy.stats import f_oneway, kruskal

df = pd.read_csv("data/lung_cancer.csv")

groups = [
    group["Blood_Pressure"].dropna()
    for _, group in df.groupby("Cancer_Status")
]

# One-way ANOVA
anova = f_oneway(*groups)

# Kruskal-Wallis test
kruskal_result = kruskal(*groups)

print("\n--- ANOVA RESULTS ---")
print("F-statistic:", round(anova.statistic, 4))
print("P-value:", round(anova.pvalue, 4))

print("\n--- KRUSKAL-WALLIS RESULTS ---")
print("H-statistic:", round(kruskal_result.statistic, 4))
print("P-value:", round(kruskal_result.pvalue, 4))

import pandas as pd
from scipy.stats import f_oneway, kruskal, pearsonr

df = pd.read_csv("data/lung_cancer.csv")

groups = [
    group["Cholesterol"].dropna()
    for _, group in df.groupby("Cancer_Status")
]

print("\n--- CHOLESTEROL BY CANCER STATUS ---")
print(
    df.groupby("Cancer_Status")["Cholesterol"]
    .agg(["count", "mean", "median", "std", "min", "max"])
    .round(2)
)

print("\n--- CHOLESTEROL ANOVA ---")
print(f_oneway(*groups))

print("\n--- CHOLESTEROL KRUSKAL-WALLIS ---")
print(kruskal(*groups))

print("\n--- CHOLESTEROL AND BLOOD PRESSURE ---")
print(pearsonr(df["Cholesterol"], df["Blood_Pressure"]))