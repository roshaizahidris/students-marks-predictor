import streamlit as st
import sklearn
import pickle
import numpy as np
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Marks Predictor", page_icon='📊')
st.title("📊 Marks Predictor")
st.write("Enter the number of hours studied (1–10) and click **Predict** to see your expected marks.")

# -------------------------
# Load Model Functions
# -------------------------
def load_model(path: str = "model.pkl"):
    try:
        with open(path, "rb") as f:
            model = pickle.load(f)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()

# Load the trained model
model = load_model("model.pkl")

# -------------------------
# User Input
# -------------------------
hours = st.number_input(
    label="Hours Studied",
    min_value=1.0,
    max_value=10.0,
    value=1.0,
    step=0.1,
    format="%.1f"
)

# -------------------------
# Prediction Button
# -------------------------
if st.button("Predict"):
    try:
        X = np.array([[hours]])   # Reshape for sklearn
        prediction = model.predict(X)
        predicted_marks = prediction[0]
        
        st.success(f"🎯 Predicted Marks: **{predicted_marks:.2f}**")
        st.balloons()
        
    except Exception as e:
        st.error(f"Prediction Failed: {e}")
