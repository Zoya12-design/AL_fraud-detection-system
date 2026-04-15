import streamlit as st
import joblib
import numpy as np
import matplotlib.pyplot as plt

# Load model and scaler
model = joblib.load("model/fraud_model.pkl")
scaler = joblib.load("model/scaler.pkl")

# Page config
st.set_page_config(page_title="Fraud Detection", layout="centered")

# Header
st.title("💳 Fraud Detection System")
st.markdown("### 🔍 AI-powered Transaction Risk Analyzer")
st.divider()

# ================= DEMO BUTTON =================

if st.button("🎲 Fill Demo Data"):
    st.session_state["time"] = 10000.0
    st.session_state["amount"] = 500.0

# ================= INPUT SECTION =================

st.subheader("📥 Transaction Details")

col1, col2 = st.columns(2)

with col1:
    time = st.number_input("⏱ Time", value=st.session_state.get("time", 0.0))

with col2:
    amount = st.number_input("💰 Amount", value=st.session_state.get("amount", 0.0))

# Advanced toggle
show_advanced = st.checkbox("⚙️ Show Advanced Features (V1–V28)")

features = []

if show_advanced:
    st.subheader("⚙️ Advanced Features")

    cols = st.columns(4)
    for i in range(28):
        with cols[i % 4]:
            val = st.number_input(f"V{i+1}", value=0.0)
            features.append(val)
else:
    features = [0.0] * 28

# ================= PREDICTION =================

if st.button("🚀 Analyze Transaction"):

    # Prepare data
    data = [time] + features + [amount]
    data = np.array(data).reshape(1, -1)

    # Scale
    data_scaled = scaler.transform(data)

    # Predict
    prob = model.predict_proba(data_scaled)[0][1]
    risk = int(prob * 100)

    # ================= OUTPUT =================

    st.divider()
    st.subheader("📊 Analysis Result")

    st.metric(label="Risk Score", value=f"{risk}/100")
    st.progress(risk)

    st.write(f"🔎 Fraud Probability: **{prob:.2f}**")

    if risk > 80:
        st.error("🚨 High Risk — Fraud Likely")
    elif risk > 50:
        st.warning("⚠️ Medium Risk — Needs Review")
    else:
        st.success("✅ Low Risk — Safe Transaction")

    st.info("💡 Tip: High risk transactions should be reviewed manually.")

    # ================= GRAPH =================

    st.subheader("📈 Risk Visualization")

    labels = ["Safe", "Fraud"]
    values = [1 - prob, prob]

    fig, ax = plt.subplots()
    ax.bar(labels, values)
    ax.set_ylabel("Probability")
    ax.set_title("Fraud vs Safe")

    st.pyplot(fig)