"""Cardiopulmonary Health Research Simulator — Bergen COPD study.

Place this file in the repository root beside data/ and results/.
This is an educational analysis of existing disease status, not a clinical tool.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "bergen_cleaned.csv"
EDA = ROOT / "results" / "bergen_eda"
STATS = ROOT / "results" / "bergen_statistics"
ML = ROOT / "results" / "bergen_ml"

RISK = ["sex", "age_cat2", "bodycomp", "smok_habits", "packyrs_10", "diabetes", "crp_cat"]
LUNG = ["COPD_control", "wholelung950", "resp_failure"]
HEART = ["sign_CACS", "cor_stenosis"]
EXTRA = {
    "COPD_control": HEART,
    "sign_CACS": LUNG,
    "cor_stenosis": LUNG,
}
LABEL = {
    "COPD_control": "COPD status",
    "sign_CACS": "Elevated coronary calcium score",
    "cor_stenosis": "Significant coronary stenosis",
    "sex": "Sex",
    "age_cat2": "Age group",
    "bodycomp": "Body composition",
    "smok_habits": "Smoking history",
    "packyrs_10": "Smoking exposure (study scale)",
    "diabetes": "Diabetes",
    "crp_cat": "CRP category",
    "wholelung950": "CT lung emphysema measure (study scale)",
    "resp_failure": "Respiratory failure",
}
BINARY = {"COPD_control", "sign_CACS", "cor_stenosis", "diabetes", "crp_cat", "resp_failure"}
NUMERIC = {"packyrs_10", "wholelung950"}
ALGORITHMS = ["Logistic_Regression", "Random_Forest"]
SOURCE = "https://doi.org/10.5061/dryad.2fqz612r4"
ARTICLE = "https://doi.org/10.1371/journal.pone.0265682"


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


@st.cache_resource
def load_model(path):
    # Only load model files produced by the trusted training script in this repo.
    return joblib.load(path)


def image_if_exists(path, caption=None):
    if path.is_file():
        st.image(str(path), caption=caption, use_column_width=True)
    else:
        st.info(f"Graph not available yet: {path.name}")


def get_results(path, script):
    if not path.is_file():
        st.warning(f"Missing {path.name}. Run `python {script}` in the repository first.")
        return None
    return load_csv(str(path))


def pretty(value, variable):
    if variable in BINARY:
        if variable == "crp_cat":
            return f"Category {int(value)}"
        return "Present" if int(value) == 1 else "Absent"
    names = {"ex": "Former smoker", "daily": "Daily smoker", "never": "Never smoked"}
    return names.get(str(value), str(value).capitalize())


def target_overview(df):
    rows = []
    for target in EXTRA:
        observed = pd.to_numeric(df[target], errors="coerce").dropna()
        rows.append({
            "Outcome": LABEL[target],
            "Measured": len(observed),
            "Positive": int(observed.sum()),
            "Missing": len(df) - len(observed),
            "Positive proportion (%)": 100 * observed.mean(),
        })
    return pd.DataFrame(rows)


def grouped_outcome(df, outcome, group):
    data = df[[group, outcome]].dropna()
    summary = data.groupby(group)[outcome].agg(
        Measured="count", Positive="sum", Proportion="mean"
    ).reset_index()
    summary[group] = summary[group].map(lambda v: pretty(v, group))
    summary["Positive proportion (%)"] = summary.pop("Proportion") * 100
    summary["Positive"] = summary["Positive"].astype(int)
    return summary.rename(columns={group: LABEL[group]})


def scenario_input(df, feature, key_prefix):
    values = df[feature].dropna()
    if values.empty:
        st.warning(f"No observed values for {LABEL[feature]}; model imputation will be used.")
        return np.nan
    key = f"{key_prefix}_{feature}"
    if feature in NUMERIC:
        values = pd.to_numeric(values, errors="coerce").dropna()
        lo, hi, med = map(float, (values.min(), values.max(), values.median()))
        if lo == hi:
            st.caption(f"{LABEL[feature]}: {lo:g}")
            return lo
        return st.number_input(
            LABEL[feature], min_value=lo, max_value=hi, value=med,
            step=max((hi - lo) / 100, 0.0001), format="%.4f", key=key
        )
    options = sorted(values.unique().tolist())
    default = values.mode().iloc[0]
    index = options.index(default)
    chosen = st.selectbox(
        LABEL[feature], options, index=index,
        format_func=lambda v: pretty(v, feature), key=key
    )
    return chosen


def page_home(df):
    st.title("Cardiopulmonary Health Research Simulator")
    st.subheader("A two-way heart–lung investigation")
    st.write(
        "We compare machine learning models using shared risk factors alone with models "
        "that also include measurements from the heart or lungs."
    )
    left, right = st.columns(2)
    with left:
        st.subheader("Heart → Lung")
        st.markdown(
            "**Target:** COPD status.\n\n"
            "**Added measurements:** coronary calcium and coronary stenosis."
        )
    with right:
        st.subheader("Lung → Heart")
        st.markdown(
            "**Targets:** elevated coronary calcium and significant coronary stenosis.\n\n"
            "**Added measurements:** COPD, CT emphysema measure and respiratory failure."
        )
    st.divider()
    a, b, c = st.columns(3)
    a.metric("Study participants", f"{len(df):,}")
    b.metric("COPD cases", int(df["COPD_control"].sum()))
    c.metric("Prediction tasks", len(EXTRA))
    st.subheader("Study sample")
    st.dataframe(target_overview(df).round(2), use_container_width=True, hide_index=True)
    st.caption("Measured cases only. These sample proportions do not represent population prevalence.")
    st.markdown(f"[Bergen dataset (Dryad)]({SOURCE}) · [Original study (PLOS ONE)]({ARTICLE})")
    st.info(
        "Use **Dataset explorer** and **Statistical analysis** to review the study, "
        "**Machine learning** to compare models, or **Scenario explorer** to investigate hypothetical profiles."
    )


def choose_direction(prefix):
    direction = st.radio(
        "Prediction direction", ["Heart → Lung", "Lung → Heart"],
        horizontal=True, key=f"{prefix}_direction"
    )
    if direction == "Heart → Lung":
        target = "COPD_control"
        st.caption("Classify COPD status using heart measurements and shared risk factors.")
    else:
        target = st.radio(
            "Cardiovascular outcome", ["sign_CACS", "cor_stenosis"],
            format_func=LABEL.get, horizontal=True, key=f"{prefix}_heart_target"
        )
        st.caption("Classify a coronary finding using lung measurements and shared risk factors.")
    return direction, target


def page_data(df):
    st.title("Dataset explorer")
    st.caption("Explore counts and proportions within the Bergen study sample.")
    col1, col2 = st.columns(2)
    with col1:
        target = st.selectbox("Outcome", list(EXTRA), format_func=LABEL.get)
    with col2:
        groups = [c for c in RISK + LUNG + HEART
                  if c != target and c not in NUMERIC]
        group = st.selectbox("Compare groups", groups, format_func=LABEL.get)
    summary = grouped_outcome(df, target, group)
    st.subheader(f"{LABEL[target]} by {LABEL[group].lower()}")
    st.bar_chart(summary.set_index(LABEL[group])["Positive proportion (%)"])
    st.dataframe(summary.round(2), use_container_width=True, hide_index=True)
    st.caption("Missing outcomes or grouping values are excluded from each comparison.")
    st.subheader("Missing measurements")
    missing = pd.DataFrame({
        "Variable": [LABEL.get(c, c) for c in df.columns],
        "Missing (%)": df.isna().mean().to_numpy() * 100
    }).set_index("Variable")
    st.bar_chart(missing)
    st.caption("Missing outcome values were not treated as negative cases.")
    with st.expander("Saved exploratory plots"):
        plots = sorted(EDA.glob("*.png"))
        if plots:
            selected = st.selectbox("Select a saved graph", plots, format_func=lambda p: p.stem.replace("_", " "))
            image_if_exists(selected)
        else:
            st.info("Run bergen_analysis.py to generate the saved plots.")


def page_statistics():
    st.title("Statistical analysis")
    stats = get_results(STATS / "statistical_results.csv", "bergen_statistics.py")
    if stats is None:
        return
    adj = stats[stats["Model"] == "Adjusted"].copy()
    a, b = st.columns(2)
    for col, (_, row) in zip([a, b], adj.iterrows()):
        col.metric(row["Outcome"], f'{row["Odds_ratio"]:.2f} OR')
        col.caption(
            f'95% CI {row["CI_lower"]:.2f}–{row["CI_upper"]:.2f} · '
            f'p = {row["P_value"]:.3g} · n = {int(row["Sample_size"])}'
        )
    image_if_exists(STATS / "adjusted_odds_ratios.png",
                    "Adjusted association with COPD. Reference odds ratio = 1.")
    shown = stats.copy()
    shown["P_value"] = shown["P_value"].map(lambda x: f"{x:.3g}")
    for name in ["Odds_ratio", "CI_lower", "CI_upper"]:
        shown[name] = shown[name].round(3)
    st.dataframe(shown, use_container_width=True, hide_index=True)
    st.caption("Adjusted model: age group, sex, smoking exposure and diabetes; complete-case analysis.")
    st.warning(
        "Associations do not establish causation. The stenosis estimate has a wide confidence interval "
        "and few positive cases. The adjustment model differs from the original publication."
    )


def page_ml():
    st.title("Machine learning results")
    metrics = get_results(ML / "model_summary.csv", "bergen_machine_learning.py")
    if metrics is None:
        return

    direction, target = choose_direction("results")
    algorithm = st.radio(
        "Algorithm", ALGORITHMS, horizontal=True,
        format_func=lambda x: x.replace("_", " "),
        key="results_algorithm"
    )

    subset = metrics[(metrics.Target == target) & (metrics.Model == algorithm)].copy()
    if subset.empty:
        st.warning("No results for this configuration.")
        return

    baseline = subset[subset.Features == "Baseline"]
    extended = subset[subset.Features == "Extended"]
    if not baseline.empty and not extended.empty:
        base = baseline.iloc[0]
        ext = extended.iloc[0]
        a, b, c = st.columns(3)
        a.metric("Baseline ROC-AUC", f'{base["ROC_AUC_mean"]:.3f}')
        b.metric("With heart indicators" if direction == "Heart → Lung" else "With lung indicators",
                 f'{ext["ROC_AUC_mean"]:.3f}')
        c.metric("AUC improvement", f'{ext["ROC_AUC_mean"] - base["ROC_AUC_mean"]:+.4f}')

    st.caption(
        "Baseline = shared risk factors. Added indicators = heart measurements in Heart → Lung, "
        "or lung measurements in Lung → Heart."
    )
    st.subheader("Performance metrics")
    chart = subset.set_index("Features")[
        ["ROC_AUC_mean", "F1_mean", "Precision_mean", "Recall_mean"]
    ].rename(index={"Baseline": "Shared risk factors", "Extended": "Risk factors + heart" if direction == "Heart → Lung" else "Risk factors + lungs"},
             columns={"ROC_AUC_mean": "ROC-AUC", "F1_mean": "F1",
                      "Precision_mean": "Precision", "Recall_mean": "Recall"})
    st.bar_chart(chart)
    display = subset[["Features"]].copy()
    display["Features"] = display["Features"].replace({
        "Baseline": "Shared risks",
        "Extended": "Shared risks + heart" if direction == "Heart → Lung" else "Shared risks + lungs"
    })
    for metric in ["Accuracy", "Balanced_Accuracy", "Precision", "Recall", "F1",
                   "ROC_AUC", "Average_Precision", "Brier"]:
        display[metric.replace("_", " ")] = [
            f"{m:.3f} ± {v:.3f}"
            for m, v in zip(subset[f"{metric}_mean"], subset[f"{metric}_std"])
        ]
    st.dataframe(display, use_container_width=True, hide_index=True)
    st.caption("Mean ± standard deviation across 15 validation folds (3 repeats × 5 folds).")

    with st.expander("ROC and precision–recall curves", expanded=False):
        image_if_exists(ML / f"{target}_evaluation.png")
    with st.expander("Confusion matrix", expanded=False):
        image_if_exists(ML / f"{target}_{algorithm}_confusion.png",
                        "Extended model: averaged out-of-fold scores at threshold 0.5.")
    with st.expander("AUC comparison across all models", expanded=False):
        image_if_exists(ML / "auc_gain_comparison.png",
                        "Error bars are fold standard deviations, not confidence intervals.")
    st.caption("Internal cross-validation only; improvements are modest and not externally validated.")


def page_simulator(df):
    st.header("Heart ↔ Lung simulator")
    st.write("Choose a prediction direction, define a hypothetical profile and compare two models.")
    st.warning(
        "For education only. Do not enter real patient information. "
        "The outputs are uncalibrated classifier scores, not personal disease risks."
    )
    direction, target = choose_direction("sim")
    if target == "cor_stenosis":
        st.caption("Exploratory: only 53 positive stenosis observations; limited precision.")
    with st.expander("Model choice", expanded=False):
        algorithm = st.radio(
            "Select model", ALGORITHMS, horizontal=True,
            format_func=lambda x: x.replace("_", " "), key="sim_algorithm"
        )
        st.caption("Logistic Regression is the default. Both algorithms were evaluated.")

    organ = "heart" if direction == "Heart → Lung" else "lung"
    added = EXTRA[target]
    model_paths = {
        name: ML / "models" / f"{target}_{algorithm}_{name}.joblib"
        for name in ["Baseline", "Extended"]
    }
    if any(not path.is_file() for path in model_paths.values()):
        st.error("A saved model is missing. Run bergen_machine_learning.py to regenerate the model files.")
        return

    with st.form(f"profile_{target}_{algorithm}", clear_on_submit=False):
        st.subheader("1. Shared risk factors")
        row = {}
        a, b = st.columns(2)
        for i, feature in enumerate(RISK):
            with [a, b][i % 2]:
                row[feature] = scenario_input(df, feature, f"{target}_shared")

        st.subheader("2. Heart measurements" if organ == "heart" else "2. Lung measurements")
        a, b = st.columns(2)
        for i, feature in enumerate(added):
            with [a, b][i % 2]:
                row[feature] = scenario_input(df, feature, f"{target}_organ")
        st.caption(
            "The baseline model uses section 1 only. The extended model uses both sections. "
            "Numeric values use original study scales."
        )
        submitted = st.form_submit_button("Compare heart–lung model scores", type="primary")

    if submitted:
        scores = {}
        for name, features in [("Baseline", RISK), ("Extended", RISK + added)]:
            model = load_model(str(model_paths[name]))
            scenario = pd.DataFrame([row], columns=features)
            positive = list(model.classes_).index(1)
            scores[name] = float(model.predict_proba(scenario)[0, positive])

        st.subheader("3. Compare the scores")
        base, ext, change = st.columns(3)
        base.metric("Shared risks only", f'{scores["Baseline"]:.3f}')
        ext.metric(f"Shared risks + {organ}", f'{scores["Extended"]:.3f}')
        diff = scores["Extended"] - scores["Baseline"]
        change.metric("Score difference", f'{diff:+.3f}')
        st.progress(float(scores["Baseline"]), text="Shared risk factors only")
        st.progress(float(scores["Extended"]), text=f"Shared risk factors + {organ} measurements")
        if abs(diff) < 0.0005:
            text = "The two models produced almost identical scores for this hypothetical profile."
        else:
            text = (f"Adding the {organ} measurements produced a "
                    f"{'higher' if diff > 0 else 'lower'} positive-class score for this hypothetical profile.")
        st.write(text)
        st.caption(
            "Both bars use a 0–1 scale. The difference compares two separately trained models. "
            "It is not a change in real disease risk, a causal effect, or a diagnosis."
        )


def page_findings():
    st.title("Research findings and limitations")
    st.markdown(
        "- COPD was associated with elevated coronary calcium and coronary stenosis in the observed sample.\n"
        "- The adjusted calcium score association was stronger than the borderline stenosis finding.\n"
        "- Adding heart or lung measurements yielded modest, inconsistent AUC changes. "
        "An association does not necessarily provide substantial additional prediction.\n"
        "- COPD and elevated calcium score classifiers showed stronger discrimination than stenosis classifiers."
    )
    st.subheader("Limitations")
    st.markdown(
        "- Cross-sectional observational design: associations do not establish direction of causation or predict future onset.\n"
        "- Selected COPD and control groups: study proportions do not estimate population prevalence.\n"
        "- Missing clinical measurements and relatively few stenosis cases.\n"
        "- Limited adjustment variables and possible residual confounding.\n"
        "- No independent external validation; fold variability is not a confidence interval.\n"
        "- Class-weighted models have not been calibrated for clinical risk estimation."
    )
    st.subheader("References")
    st.markdown(
        f"- [Eagan & Svendsen (2022), Bergen COPD dataset — Dryad]({SOURCE})\n"
        f"- [Svendsen et al. (2022), original study — PLOS ONE]({ARTICLE})"
    )


def main():
    st.set_page_config(
        page_title="Cardiopulmonary Health Research Simulator",
        page_icon="🫁",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    st.markdown(
        """<style>
        .block-container {max-width: 1200px; padding-top: 2.0rem;}
        div[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.25);
            border-radius: 12px; padding: 14px;}
        </style>""",
        unsafe_allow_html=True
    )
    st.sidebar.title("NeuroTech DevLab")
    st.sidebar.caption("Cardiopulmonary research")
    page = st.sidebar.radio(
        "Navigation",
        ["Overview", "Dataset explorer", "Statistical analysis",
         "Machine learning", "Scenario explorer", "Findings"]
    )
    st.sidebar.caption("Bergen COPD study · research only")
    if not DATA.is_file():
        st.error(f"Missing cleaned dataset: {DATA.name}. Run clean_bergen.py first.")
        return
    df = load_csv(str(DATA))
    required = set(RISK + LUNG + HEART)
    if not required.issubset(df.columns):
        st.error(f"Dataset is missing columns: {sorted(required - set(df.columns))}")
        return
    if page == "Overview":
        page_home(df)
    elif page == "Dataset explorer":
        page_data(df)
    elif page == "Statistical analysis":
        page_statistics()
    elif page == "Machine learning":
        page_ml()
    elif page == "Scenario explorer":
        page_simulator(df)
    else:
        page_findings()


if __name__ == "__main__":
    main()