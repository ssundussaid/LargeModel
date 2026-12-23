"""Do lung measures add to heart prediction, and do heart measures add to COPD prediction?"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import bergen_models as m

df = pd.read_stata(m.FILE, convert_categoricals=False)
data = df.dropna(subset=["sign_CACS"])
y = data["sign_CACS"].astype(int)

p = m.oof_probabilities(data[m.RISK + m.LUNG], y, m.MODELS["logistic"])

ConfusionMatrixDisplay.from_predictions(
    y, (p >= 0.5).astype(int),
    display_labels=["100 or below", "Over 100"], cmap="Blues")
plt.title("Calcium score: logistic regression")
plt.savefig("confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()

# Column names from the Bergen dataset. Targets are coded 0/1.
FILE = "Bergen_COPD_coronary_dataset.dta"
RISK = ["sex", "age_cat2", "bodycomp", "smok_habits", "packyrs_10", "diabetes", "crp_cat"]
LUNG = ["COPD_control", "wholelung950", "resp_failure"]
HEART = ["sign_CACS", "cor_stenosis"]
CATEGORICAL = [c for c in RISK + LUNG + HEART if c not in ["packyrs_10", "wholelung950"]]

TASKS = [  # (target, baseline inputs, added inputs)
    ("sign_CACS", RISK, LUNG),        # primary
    ("cor_stenosis", RISK, LUNG),     # secondary
    ("COPD_control", RISK, HEART),    # exploratory reverse direction
]
MODELS = {
    "logistic": LogisticRegression(max_iter=5000),
    "forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=10, random_state=42),
}

def make_pipeline(features, model):
    cat = [f for f in features if f in CATEGORICAL]
    num = [f for f in features if f not in CATEGORICAL]
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])
    return Pipeline([("prep", prep), ("model", model)])

def oof_probabilities(X, y, model, repeats=10):
    """Out-of-fold probabilities, averaged over repeated 5-fold splits."""
    runs = []
    for seed in range(repeats):
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        pipe = make_pipeline(list(X.columns), model)
        runs.append(cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1])
    return np.mean(runs, axis=0)

def bootstrap_difference(y, base, full, n=2000):
    rng, diffs = np.random.default_rng(42), []
    while len(diffs) < n:
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            diffs.append(roc_auc_score(y[i], full[i]) - roc_auc_score(y[i], base[i]))
    return np.percentile(diffs, [2.5, 97.5])

def run(df):
    rows = []
    for target, baseline, added in TASKS:
        data = df.dropna(subset=[target])
        y = data[target].astype(int).to_numpy()
        for name, model in MODELS.items():
            base = oof_probabilities(data[baseline], y, model)
            full = oof_probabilities(data[baseline + added], y, model)
            low, high = bootstrap_difference(y, base, full)
            for label, p in (("baseline", base), ("baseline+added", full)):
                rows.append({"target": target, "model": name, "inputs": label,
                             "n": len(y), "positives": int(y.sum()),
                             "roc_auc": roc_auc_score(y, p),
                             "pr_auc": average_precision_score(y, p),
                             "brier": brier_score_loss(y, p)})
            rows[-1].update(auc_gain=roc_auc_score(y, full) - roc_auc_score(y, base),
                            gain_low=low, gain_high=high)
    return pd.DataFrame(rows)

if __name__ == "__main__":
    df = pd.read_stata(FILE, convert_categoricals=False)
    needed = set(RISK + LUNG + HEART)
    missing = sorted(needed - set(df.columns))
    if missing:
        raise SystemExit(f"Not found: {missing}\nAvailable: {list(df.columns)}")
    results = run(df)
    results.to_csv("bergen_results.csv", index=False)
    print(results.round(3).to_string(index=False))






