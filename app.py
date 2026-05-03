import streamlit as st
import numpy as np
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt
from digital_twin import DigitalTwin

# =========================
# LOAD MODEL + SCALER
# =========================
model = tf.keras.models.load_model("mc_model.keras", compile=False)
scaler = joblib.load("scaler.pkl")

# =========================
# DIGITAL TWIN
# =========================
twin = DigitalTwin()

SEQ_LEN = 20
buffer = []

# store history for trend plots
prediction_history = []
uncertainty_history = []

st.title("🧠 Predictive Maintenance Dashboard (MC Dropout)")

# live prediction chart
chart = st.line_chart()

# =========================
# MC DROPOUT FUNCTION
# =========================

def mc_predict(model, X, n=30):
    preds = []

    for _ in range(n):
        p = model(X, training=True)

        # if model returns list, take first output
        if isinstance(p, list):
            p = p[0]

        preds.append(p.numpy())

    preds = np.array(preds)

    return preds.mean(), preds.std()
# =========================
# REAL-TIME LOOP
# =========================
for i in range(200):

    # generate digital twin data
    data = twin.generate()
    buffer.append(data)

    if len(buffer) >= SEQ_LEN:

        # keep last 20 readings
        seq = np.array(buffer[-SEQ_LEN:])
        seq_scaled = scaler.transform(seq)
        X_input = seq_scaled.reshape(1, SEQ_LEN, 2)

        # MC prediction
        mean, std = mc_predict(model, X_input)

        # store history
        prediction_history.append(mean)
        uncertainty_history.append(std)

        # confidence interval
        lower = mean - 3 * std
        upper = mean + 3 * std

        # =========================
        # PREDICTION DISPLAY
        # =========================
        st.write(f"Prediction: {mean:.4f} ± {std:.4f}")

        # =========================
        # LIVE PREDICTION CHART
        # =========================
        chart.add_rows([[mean]])

        # =========================
        # UNCERTAINTY TREND
        # =========================
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(uncertainty_history, marker='o')
        ax.set_title("Uncertainty Trend")
        ax.set_ylabel("Std Dev")
        ax.set_xlabel("Time Step")
        st.pyplot(fig)

        # =========================
        # WARNING SYSTEM
        # =========================
        if std > 0.1:
            st.warning("⚠ High uncertainty detected!")