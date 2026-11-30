import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb


APP_DIR = Path(__file__).resolve().parent
ARTIFACTS = APP_DIR / "artifacts"
CASE_LABELS = {
    "caught_fraud": "Caught fraud",
    "missed_fraud": "Missed fraud",
    "false_alarm": "False alarm",
    "correct_approval": "Correct approval",
}
MAX_ROWS = 10_000
TEAL = "#067969"
RED = "#b4403b"


@st.cache_resource
def load_artifacts():
    model = joblib.load(ARTIFACTS / "xgb_model.joblib")
    metadata = json.loads((ARTIFACTS / "model_meta.json").read_text(encoding="utf-8"))
    examples = pd.read_csv(ARTIFACTS / "sample_transactions.csv")
    return model, metadata, examples


def score_transactions(model, features, threshold):
    scores = model.predict_proba(features)[:, 1].astype("float64")
    decisions = np.where(scores >= threshold, "Flag for review", "Approve")
    return scores, decisions


def read_feature_csv(upload, feature_names):
    frame = pd.read_csv(upload, nrows=MAX_ROWS + 1)
    if frame.empty:
        raise ValueError("The CSV has no transaction rows.")
    if len(frame) > MAX_ROWS:
        raise ValueError(f"Upload up to {MAX_ROWS:,} rows at a time.")
    missing = [name for name in feature_names if name not in frame]
    if missing:
        raise ValueError("Missing feature columns — " + ", ".join(missing))
    try:
        features = frame[feature_names].astype("float32")
    except (ValueError, TypeError) as exc:
        raise ValueError("Feature columns must contain numbers.") from exc
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Feature columns must contain finite numbers in every row.")
    return features


def feature_label(name):
    labels = {
        "amt": "Transaction amount",
        "amt_log": "Log transaction amount",
        "tx_hour": "Hour of day",
        "tx_dayofweek": "Day of week",
        "tx_month": "Month",
        "card_amt_sum_24h": "Card spend in previous 24h",
        "card_tx_count_24h": "Card transactions in previous 24h",
        "card_tx_count_1h": "Card transactions in previous hour",
        "card_amt_zscore_past": "Amount compared with card history",
        "dist_km": "Customer-to-merchant distance",
        "time_since_last_tx_sec": "Time since previous transaction",
    }
    return labels.get(name, name.replace("_", " ").capitalize())


def contribution_chart(model, row):
    values = model.get_booster().predict(xgb.DMatrix(row), pred_contribs=True)[0, :-1]
    top = np.argsort(np.abs(values))[-6:][::-1]
    contributions = pd.DataFrame({
        "Feature": [feature_label(row.columns[i]) for i in top],
        "Contribution": values[top],
    })
    return alt.Chart(contributions).mark_bar(cornerRadius=4, size=16).encode(
        x=alt.X("Contribution:Q", title="Contribution to fraud log-odds"),
        y=alt.Y("Feature:N", title=None, sort=contributions["Feature"].tolist()),
        color=alt.condition(alt.datum.Contribution > 0, alt.value(RED), alt.value(TEAL)),
        tooltip=["Feature:N", alt.Tooltip("Contribution:Q", format="+.3f")],
    ).properties(height=190)


def render_assessment(score, threshold, decision):
    status = "flag" if decision == "Flag for review" else "approve"
    st.html(f"""
    <div class="assessment {status}">
        <div class="assessment-top">
            <div><div class="assessment-label">Fraud score</div><strong>{score:.1%}</strong></div>
            <span class="decision">{decision}</span>
        </div>
        <div class="score-track" role="img"
             aria-label="Fraud score {score:.1%}. Review threshold {threshold:.1%}.">
            <div class="score-fill" style="width:{score * 100:.4f}%"></div>
            <div class="threshold-marker" style="left:{threshold * 100:.4f}%"></div>
        </div>
        <div class="track-labels"><span>0%</span><span>Cutoff {threshold:.2%}</span><span>100%</span></div>
    </div>
    """)


st.set_page_config(page_title="Fraud Review · CSD 302", layout="wide")
st.html(APP_DIR / "style.css")
st.html("""
<div class="app-brand">
    <div class="brand-main"><span class="brand-mark" aria-hidden="true"></span><span>Fraud Review</span></div>
    <span class="brand-context">CSD 302 &nbsp; / &nbsp; Machine Learning</span>
</div>
""")

try:
    model, metadata, examples = load_artifacts()
except FileNotFoundError:
    st.error("Run the notebook export and copy the model files into app/artifacts.")
    st.stop()

feature_names = metadata["feature_names"]
threshold = float(metadata["optimal_threshold"])
metrics = metadata["test_metrics"]
review, performance, batch = st.tabs(["Transaction review", "Model performance", "Score a CSV"])

with review:
    st.html(f"""
    <section class="review-hero">
        <div>
            <p class="hero-kicker">Credit card fraud detection</p>
            <h1>Transaction review</h1>
            <p>Score a held-out transaction and see why the model flags or approves it.</p>
        </div>
        <div class="hero-cutoff"><span>Validation cutoff</span><strong>{threshold:.2%}</strong><small>Chosen by dollar cost</small></div>
    </section>
    """)

    choice_col, score_col = st.columns([1, 1.32], gap="large")
    with choice_col.container(border=True):
        st.subheader("Choose a transaction")
        choice = st.selectbox(
            "Held-out example", examples.index,
            format_func=lambda i: (
                f"{i + 1:02d} · {CASE_LABELS[examples.at[i, 'case_type']]} · "
                f"USD {examples.at[i, 'amt']:,.2f}"
            ),
        )
        example = examples.loc[choice]
        actual = "Fraud" if int(example["y_true"]) else "Legitimate"
        st.html(f"""
        <dl class="case-details">
            <div><dt>Transaction amount</dt><dd>&#36;{example['amt']:,.2f}</dd></div>
            <div><dt>Actual label</dt><dd>{actual}</dd></div>
            <div><dt>Card transactions in previous 24h</dt><dd>{example['card_tx_count_24h']:,.0f}</dd></div>
        </dl>
        """)
    row = examples.loc[[choice], feature_names].astype("float32")
    scores, decisions = score_transactions(model, row, threshold)
    with score_col.container(border=True):
        st.subheader("Fraud assessment")
        render_assessment(float(scores[0]), threshold, decisions[0])
        st.caption("XGBoost score on Sparkov simulated data. The score may be uncalibrated.")

    with st.container(border=True):
        st.subheader("What moved the score?")
        st.caption("Red pushes toward fraud. Teal pushes toward approval. The six strongest feature effects are shown.")
        st.altair_chart(contribution_chart(model, row), width="stretch")

with performance:
    st.title("Model performance")
    st.caption("Held-out Sparkov transactions scored at the cutoff selected on validation.")
    summary = st.columns(4)
    summary[0].metric("Average precision", f"{metrics['auprc']:.3f}", border=True)
    summary[1].metric("ROC-AUC", f"{metrics['roc_auc']:.3f}", border=True)
    summary[2].metric("Fraud recall", f"{metrics['recall']:.1%}", border=True)
    summary[3].metric("Flag precision", f"{metrics['precision']:.1%}", border=True)

    matrix_col, cost_col = st.columns([1, 1.15], gap="large")
    with matrix_col.container(border=True):
        st.subheader("Decision counts")
        matrix = pd.DataFrame(
            {"Approved": [metrics["tn"], metrics["fn"]], "Flagged": [metrics["fp"], metrics["tp"]]},
            index=pd.Index(["Legitimate", "Fraud"], name="Actual label"),
        )
        st.dataframe(matrix, width="stretch")
        st.caption(f"{matrix.to_numpy().sum():,} transactions in the later test file.")
    with cost_col.container(border=True):
        st.subheader("Estimated cost")
        costs = pd.DataFrame({
            "Decision rule": ["Model cutoff", "Approve all", "Flag all"],
            "Cost": [metrics["total_cost"], metrics["approve_all_cost_usd"], metrics["flag_all_cost_usd"]],
        })
        chart = alt.Chart(costs).mark_bar(cornerRadius=4, size=22).encode(
            x=alt.X("Cost:Q", title="Cost (USD)", axis=alt.Axis(format="~s")),
            y=alt.Y("Decision rule:N", title=None, sort=costs["Decision rule"].tolist()),
            color=alt.condition(alt.datum["Decision rule"] == "Model cutoff", alt.value(TEAL), alt.value("#9eafb7")),
            tooltip=["Decision rule:N", alt.Tooltip("Cost:Q", format="$,.2f")],
        ).properties(height=126)
        st.altair_chart(chart, width="stretch")
        st.caption(f"USD {metadata['fp_cost_usd']:.0f} per false alarm. A missed fraud costs the transaction amount.")

    st.write(f"**Model** · XGBoost ({metadata['xgboost_variant']})  \n"
             f"**Imbalance strategy** · {metadata['imbalance_strategy']}")
    st.caption("These results measure performance on simulated data.")

with batch:
    st.title("Score a CSV")
    st.write(f"Upload up to {MAX_ROWS:,} rows with the {len(feature_names)} engineered features used by the Colab notebook.")
    st.download_button(
        "Download example CSV",
        examples[feature_names].to_csv(index=False),
        "example_features.csv",
        "text/csv",
    )
    upload = st.file_uploader("Upload an engineered feature CSV", type=["csv"])
    if upload is not None:
        try:
            inputs = read_feature_csv(upload, feature_names)
        except (ValueError, UnicodeError, pd.errors.ParserError) as exc:
            st.error(str(exc))
        else:
            scores, decisions = score_transactions(model, inputs, threshold)
            results = pd.DataFrame({"Fraud score": scores, "Decision": decisions})
            st.success(f"Scored {len(results):,} rows. Flagged {int((scores >= threshold).sum()):,} for review.")
            st.dataframe(
                results, width="stretch", hide_index=True,
                column_config={"Fraud score": st.column_config.NumberColumn(format="percent")},
            )
            st.download_button(
                "Download scores", inputs.join(results).to_csv(index=False), "fraud_scores.csv", "text/csv",
            )
