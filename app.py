import pandas as pd
import streamlit as st
from model import check, decide, demo_data, outcome, train

st.set_page_config(page_title="FraudShield", layout="wide")
st.title("FraudShield: card payment risk check")


@st.cache_resource(show_spinner="Training 6 models. This can take a few minutes on large files.")
def build(df, target):
    return train(df, target)


with st.sidebar:
    upload = st.file_uploader("Labelled payments (CSV with a Class column)", type="csv")
    target = st.slider("Share of fraud to catch", 0.60, 0.99, 0.92, 0.01)
try:
    r = build(check(pd.read_csv(upload)) if upload else demo_data(), target)
except Exception as e:
    st.error(f"Could not train: {e}")
    st.stop()
if not upload:
    st.info("Showing synthetic demo data. Results do not reflect real-world accuracy.")

one, many, quality = st.tabs(["Check a payment", "Check a file", "Model quality"])

with one:
    i = st.number_input("Start from test payment number", 0, len(r["X_test"]) - 1, 0)
    row = r["X_test"].iloc[[i]].astype(float)
    edited = st.data_editor(row, hide_index=True, key=f"row{i}")
    if edited.isna().any().any():
        st.warning("Fill in every value to get a decision.")
    else:
        p = float(r["pipe"].predict_proba(edited)[0, 1])
        d = str(decide(p, r["review_at"], r["block_at"]))
        show = {"Approve": st.success, "Review": st.warning, "Block": st.error}[d]
        advice = {"Approve": "let the payment through.",
                  "Review": "confirm with the customer (OTP or call) before completing.",
                  "Block": "hold the payment and contact the customer."}[d]
        show(f"{d}: {advice} Risk score {p:.1%}.")

with many:
    st.write("Upload payments with the same feature columns as the training data.")
    f = st.file_uploader("Payments to score", type="csv", key="score")
    if f:
        try:
            data = pd.read_csv(f)
            p = r["pipe"].predict_proba(data[r["features"]].astype(float))[:, 1]
            data = data.assign(risk_score=p.round(4), decision=decide(p, r["review_at"], r["block_at"]))
            data = data.sort_values("risk_score", ascending=False)
            st.dataframe(data.head(500), hide_index=True)
            st.download_button("Download results", data.to_csv(index=False), "scored.csv")
        except Exception as e:
            st.error(f"Could not score this file. Check for missing or non-numeric columns. {e}")

with quality:
    st.write(f"Selected model: {r['name']} (best validation PR-AUC)")
    for col, (k, v) in zip(st.columns(3), outcome(r["y_test"], r["p_test"], r["review_at"]).items()):
        col.metric(k.capitalize(), v)
    st.dataframe(r["table"].round(3), hide_index=True)
