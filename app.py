
import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Load Model & Feature Names
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    model = joblib.load("best_model.joblib")
    feature_names = joblib.load("feature_names.joblib")
    return model, feature_names

model, feature_names = load_model()

# ---------------------------------------------------------------------------
# App Layout
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Imbalanced Classification App", layout="wide")
st.title("Imbalanced Data Classification")
st.markdown(
    "This app uses the **best-performing model (LR + SMOTE)** from Assignment 5 "
    "to predict the minority class on imbalanced data."
)

st.sidebar.header("Input Features")
st.sidebar.markdown("Adjust the sliders to set feature values:")

# Create input sliders
input_values = []
for feat in feature_names:
    # val = st.sidebar.slider(feat, min_value=-5.0, max_value=5.0, value=0.0, step=0.1)
    val = st.sidebar.slider(feat, min_value=0.0, max_value=1.0, value=0.5, step=0.01)
    input_values.append(val)

# Predict button
input_array = np.array(input_values).reshape(1, -1)

if st.sidebar.button("Predict"):
    prediction = model.predict(input_array)[0]
    probability = model.predict_proba(input_array)[0]

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Prediction Result")
        if prediction == 1:
            st.error("Class 1 (Minority)")
        else:
            st.success("Class 0 (Majority)")

    with col2:
        st.subheader("Prediction Probability")
        prob_df = pd.DataFrame({
            "Class": ["Class 0 (Majority)", "Class 1 (Minority)"],
            "Probability": [probability[0], probability[1]]
        })
        st.dataframe(prob_df, hide_index=True)

    st.markdown("### Confidence for Class 1 (Minority)")
    st.progress(float(probability[1]))
else:
    st.info("Set the feature values in the sidebar and click **Predict**.")
