from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    roc_curve,
    precision_recall_curve,
    ConfusionMatrixDisplay
)

# 1. Load cleaned dataset
df = pd.read_csv("data/bergen_cleaned.csv")

output = Path("results/bergen_ml")
output.mkdir(parents=True, exist_ok=True)

model_folder = output / "models"
model_folder.mkdir(exist_ok=True)

# 2. Define predictor groups
RISK = [
    "sex",
    "age_cat2",
    "bodycomp",
    "smok_habits",
    "packyrs_10",
    "diabetes",
    "crp_cat"
]

LUNG = [
    "COPD_control",
    "wholelung950",
    "resp_failure"
]

HEART = [
    "sign_CACS",
    "cor_stenosis"
]

NUMERIC = [
    "packyrs_10",
    "wholelung950"
]

# 3. Define prediction tasks
TASKS = [
    ("sign_CACS", RISK, LUNG),
    ("cor_stenosis", RISK, LUNG),
    ("COPD_control", RISK, HEART)
]

# 4. Define machine learning models
MODELS = {
    "Logistic_Regression": LogisticRegression(
        max_iter=5000,
        class_weight="balanced"
    ),

    "Random_Forest": RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

# 5. Build preprocessing pipeline
def make_pipeline(features, model):

    numeric = [
        col for col in features
        if col in NUMERIC
    ]

    categorical = [
        col for col in features
        if col not in NUMERIC
    ]

    preprocessing = ColumnTransformer([
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(
                    strategy="median"
                )),
                ("scaler", StandardScaler())
            ]),
            numeric
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(
                    strategy="most_frequent"
                )),
                ("encoder", OneHotEncoder(
                    handle_unknown="ignore"
                ))
            ]),
            categorical
        )
    ])

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", clone(model))
    ])

# 6. Repeated stratified cross-validation
results = []

REPEATS = 3
FOLDS = 5

for target, baseline, additional in TASKS:

    data = df.dropna(subset=[target]).reset_index(drop=True)

    y = data[target].astype(int)

    print(f"\nPrediction task: {target}")
    print("Samples:", len(y))
    print("Positive cases:", y.sum())

    feature_sets = {
        "Baseline": baseline,
        "Extended": baseline + additional
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for model_name, model in MODELS.items():

        for feature_name, features in feature_sets.items():

            print(
                f"Training {model_name} - {feature_name}",
                flush=True
            )

            X = data[features]
            all_oof = []

            for repeat in range(REPEATS):

                cv = StratifiedKFold(
                    n_splits=FOLDS,
                    shuffle=True,
                    random_state=42 + repeat
                )

                oof = np.zeros(len(y))

                for fold, (train, test) in enumerate(
                    cv.split(X, y)
                ):

                    pipeline = make_pipeline(
                        features, model
                    )

                    pipeline.fit(
                        X.iloc[train],
                        y.iloc[train]
                    )

                    probabilities = pipeline.predict_proba(
                        X.iloc[test]
                    )[:, 1]

                    predictions = (
                        probabilities >= 0.5
                    ).astype(int)

                    y_test = y.iloc[test]

                    oof[test] = probabilities

                    results.append({
                        "Target": target,
                        "Model": model_name,
                        "Features": feature_name,
                        "Repeat": repeat + 1,
                        "Fold": fold + 1,
                        "Accuracy": accuracy_score(
                            y_test, predictions
                        ),
                        "Balanced_Accuracy":
                            balanced_accuracy_score(
                                y_test, predictions
                            ),
                        "Precision": precision_score(
                            y_test, predictions,
                            zero_division=0
                        ),
                        "Recall": recall_score(
                            y_test, predictions,
                            zero_division=0
                        ),
                        "F1": f1_score(
                            y_test, predictions,
                            zero_division=0
                        ),
                        "ROC_AUC": roc_auc_score(
                            y_test, probabilities
                        ),
                        "Average_Precision":
                            average_precision_score(
                                y_test, probabilities
                            ),
                        "Brier": brier_score_loss(
                            y_test, probabilities
                        )
                    })

                all_oof.append(oof)

            # 7. Average out-of-fold predictions
            mean_oof = np.mean(all_oof, axis=0)

            curve_label = (
                f"{model_name} - {feature_name}"
            )

            # ROC curve
            fpr, tpr, _ = roc_curve(y, mean_oof)

            axes[0].plot(
                fpr,
                tpr,
                label=curve_label
            )

            # Precision-recall curve
            precision, recall, _ = precision_recall_curve(
                y, mean_oof
            )

            axes[1].plot(
                recall,
                precision,
                label=curve_label
            )

            # Confusion matrix
            if feature_name == "Extended":

                ConfusionMatrixDisplay.from_predictions(
                    y,
                    (mean_oof >= 0.5).astype(int),
                    cmap="Blues"
                )

                plt.title(f"{target} - {model_name}")
                plt.tight_layout()

                plt.savefig(
                    output /
                    f"{target}_{model_name}_confusion.png",
                    dpi=300
                )

                plt.close()

            # 8. Train final model for research application
            final_model = make_pipeline(
                features, model
            )

            final_model.fit(X, y)

            joblib.dump(
                final_model,
                model_folder /
                f"{target}_{model_name}_{feature_name}.joblib"
            )

    # Save evaluation graphs
    axes[0].plot([0, 1], [0, 1], "--", color="grey")
    axes[0].set_title("ROC curves")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")

    axes[1].axhline(
        y.mean(),
        linestyle="--",
        color="grey"
    )

    axes[1].set_title("Precision-recall curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")

    for ax in axes:
        ax.legend(fontsize=7)

    fig.suptitle(target)
    fig.tight_layout()

    fig.savefig(
        output / f"{target}_evaluation.png",
        dpi=300
    )

    plt.close(fig)

# 9. Calculate average performance and variability
results = pd.DataFrame(results)

results.to_csv(
    output / "cross_validation_results.csv",
    index=False
)

metrics = [
    "Accuracy",
    "Balanced_Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC_AUC",
    "Average_Precision",
    "Brier"
]

summary = results.groupby(
    ["Target", "Model", "Features"]
)[metrics].agg(["mean", "std"])

summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in summary.columns
]

summary = summary.reset_index()

summary.to_csv(
    output / "model_summary.csv",
    index=False
)

# 10. Compare baseline and extended models
paired = results.pivot(
    index=["Target", "Model", "Repeat", "Fold"],
    columns="Features",
    values="ROC_AUC"
)

paired["AUC_Gain"] = (
    paired["Extended"] - paired["Baseline"]
)

gain = paired.groupby(
    ["Target", "Model"]
)["AUC_Gain"].agg(["mean", "std"])

gain.to_csv(
    output / "auc_improvement.csv"
)

print("\nMachine Learning Results:")
print(summary.round(4).to_string(index=False))

print("\nAUC Improvement:")
print(gain.round(4))

print("\nMachine learning completed successfully!")