import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model

TIME_STEPS = 10
MODEL_PATH = r"/Users/alan/Desktop/NNDL/lab 9/autoencoder_model.keras"


def create_sequences(data, time_steps=TIME_STEPS):
    X = []
    for i in range(len(data) - time_steps):
        X.append(data[i: i + time_steps])
    return np.array(X)


def preprocess_temperature(df: pd.DataFrame) -> pd.DataFrame:
    """
    Matches your notebook logic:
    - If first column contains tab-separated 'Date time\tTemperature', split it.
    - Ensure Temperature numeric
    - Fill missing with mean
    """
    df = df.copy()

    # If Temperature already exists, use it
    if "Temperature" in df.columns:
        df["Temperature"] = pd.to_numeric(df["Temperature"], errors="coerce")
        df["Temperature"] = df["Temperature"].fillna(df["Temperature"].mean())
        return df

    # Otherwise try splitting first column by tab
    first_col = df.columns[0]
    split = df[first_col].astype(str).str.split("\t", expand=True)
    if split.shape[1] >= 2:
        df["Date time"] = split[0]
        df["Temperature"] = pd.to_numeric(split[1], errors="coerce")
        df["Temperature"] = df["Temperature"].fillna(df["Temperature"].mean())
        return df

    raise ValueError("Could not find 'Temperature'. CSV must have Temperature column or tab-separated first column.")


def reconstruction_errors(model, X):
    X_hat = model.predict(X, verbose=0)
    return np.mean((X - X_hat) ** 2, axis=(1, 2)), X_hat


st.set_page_config(page_title="Temperature Autoencoder", layout="wide")
st.title("🌡️ Temperature Reconstruction + Anomaly Detection")

# --- Model load ---
if "PASTE_YOUR_MODEL_FULL_PATH_HERE" in MODEL_PATH:
    st.warning("Edit MODEL_PATH at the top of app.py and paste your full model path, then rerun.")
    st.stop()

try:
    model = load_model(MODEL_PATH)
    st.success(f"✅ Loaded model: {MODEL_PATH}")
except Exception as e:
    st.error(f"❌ Failed to load model from:\n{MODEL_PATH}\n\nError:\n{e}")
    st.stop()

# --- Upload CSV ---
uploaded = st.file_uploader("Upload testing CSV", type=["csv"])
if not uploaded:
    st.info("Upload a CSV to run the model.")
    st.stop()

# --- Read + preprocess ---
try:
    df = pd.read_csv(uploaded)
    df = preprocess_temperature(df)
except Exception as e:
    st.error(f"❌ CSV preprocessing failed: {e}")
    st.stop()

st.subheader("Data preview")
st.dataframe(df.head(20), use_container_width=True)

# --- Scale (simple version) ---
# Note: This fits on uploaded file. Best practice is to load the same scaler used in training.
scaler = MinMaxScaler()
scaled = scaler.fit_transform(df[["Temperature"]].values)

# --- Create sequences ---
X = create_sequences(scaled, TIME_STEPS)
if len(X) == 0:
    st.error(f"Not enough rows for TIME_STEPS={TIME_STEPS}. Need at least {TIME_STEPS + 1} rows.")
    st.stop()

# --- Predict + errors ---
errors, X_hat = reconstruction_errors(model, X)

# --- Threshold controls ---
st.sidebar.header("Threshold")
mode = st.sidebar.selectbox("Choose threshold mode", ["Percentile", "Manual"])
if mode == "Percentile":
    perc = st.sidebar.slider("Percentile", 90, 99, 95)
    thresh = float(np.percentile(errors, perc))
else:
    thresh = float(st.sidebar.number_input("Manual MSE threshold", min_value=0.0, value=float(np.mean(errors) + 2*np.std(errors))))

flags = errors > thresh

# Align each window's score to the last row in that window
end_idx = np.arange(TIME_STEPS, TIME_STEPS + len(errors))
out = df.iloc[end_idx].copy().reset_index(drop=True)
out["recon_error"] = errors
out["is_anomaly"] = flags

st.subheader("Results")
c1, c2, c3 = st.columns(3)
c1.metric("Windows evaluated", len(out))
c2.metric("Anomalies", int(out["is_anomaly"].sum()))
c3.metric("Threshold (MSE)", f"{thresh:.8f}")

st.dataframe(out.head(50), use_container_width=True)

# --- Plot Temperature + anomalies ---
st.subheader("Plots")

fig1 = plt.figure()
plt.plot(out["Temperature"].values, label="Temperature")
anom_idx = np.where(out["is_anomaly"].values)[0]
plt.scatter(anom_idx, out.loc[out["is_anomaly"], "Temperature"].values, marker="x", label="Anomaly")
plt.title("Temperature with anomalies")
plt.legend()
st.pyplot(fig1)

fig2 = plt.figure()
plt.plot(out["recon_error"].values, label="Reconstruction Error (MSE)")
plt.axhline(thresh, linestyle="--", label="Threshold")
plt.title("Reconstruction error")
plt.legend()
st.pyplot(fig2)

# --- Download ---
st.subheader("Download")
st.download_button(
    "Download results CSV",
    data=out.to_csv(index=False).encode("utf-8"),
    file_name="anomaly_results.csv",
    mime="text/csv",
)
