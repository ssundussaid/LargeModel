import pandas as pd

df = pd.read_csv("data/lung_model_data.csv")

print("1. Average age and lung capacity by disease")
print(
    df.groupby("Disease Type")[["Age", "Lung Capacity"]]
    .mean()
    .round(2)
)

print("\n2. Smoking status by disease (%)")
print(
    pd.crosstab(
        df["Disease Type"],
        df["Smoking Status"],
        normalize="index"
    ).round(3) * 100
)

print("\n3. Gender by disease (%)")
print(
    pd.crosstab(
        df["Disease Type"],
        df["Gender"],
        normalize="index"
    ).round(3) * 100
)

print("\n4. Feature ranges by disease")
print(
    df.groupby("Disease Type")[["Age", "Lung Capacity"]]
    .agg(["min", "max", "std"])
    .round(2)
)