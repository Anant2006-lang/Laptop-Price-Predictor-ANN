import streamlit as st
import pandas as pd
import numpy as np
import joblib

from tensorflow.keras.models import load_model

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="Laptop Price Predictor",
    page_icon="💻",
    layout="wide"
)

# ---------------- CSS ---------------- #

st.markdown("""
<style>

.main{
    background-color:#0E1117;
}

.title{
    text-align:center;
    color:#00C6FF;
    font-size:45px;
    font-weight:bold;
}

.subtitle{
    text-align:center;
    color:white;
    font-size:18px;
    margin-bottom:25px;
}

.stButton>button{
    width:100%;
    background:#00C6FF;
    color:white;
    font-size:22px;
    border-radius:10px;
    height:55px;
}

.stButton>button:hover{
    background:#0094cc;
}

.result{
    background:#1f2937;
    color:white;
    padding:20px;
    border-radius:15px;
    text-align:center;
    font-size:30px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD FILES ---------------- #

model = load_model("laptop_price_prediction_model.h5")

scaler = joblib.load("scaler.pkl")

feature_columns = joblib.load("feature_columns.pkl")

# ---------------- TITLE ---------------- #

st.markdown(
    "<div class='title'>💻 Laptop Price Prediction</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>Predict Laptop Price using Artificial Neural Network</div>",
    unsafe_allow_html=True)

# ---------------- EMPTY FEATURE VECTOR ---------------- #

input_df = pd.DataFrame(
    np.zeros((1, len(feature_columns))),
    columns=feature_columns
)

# ---------------- EXTRACT OPTIONS ---------------- #

def extract_options(prefix):

    return sorted([
        c.replace(prefix, "")
        for c in feature_columns
        if c.startswith(prefix)
    ])

companies = extract_options("Company_")

types = extract_options("TypeName_")

screens = extract_options("ScreenResolution_")

cpus = extract_options("Cpu_")

memories = extract_options("Memory_")

gpus = extract_options("Gpu_")

operating_systems = extract_options("OpSys_")

# ---------------- ACTIVATE ONE HOT ---------------- #

def activate(column_name):

    if column_name in input_df.columns:

        input_df.loc[0, column_name] = 1
# ---------------- USER INPUTS ---------------- #

left, right = st.columns(2)

with left:

    inches = st.slider(
        "Screen Size (Inches)",
        min_value=10.0,
        max_value=20.0,
        value=15.6,
        step=0.1
    )

    ram = st.selectbox(
        "RAM (GB)",
        [2,4,6,8,12,16,24,32,64]
    )

    weight = st.slider(
        "Weight (kg)",
        min_value=0.7,
        max_value=5.0,
        value=2.0,
        step=0.1
    )

    company = st.selectbox(
        "Company",
        companies
    )

with right:

    laptop_type = st.selectbox(
        "Laptop Type",
        types
    )

    screen = st.selectbox(
        "Screen Resolution",
        screens
    )

    cpu = st.selectbox(
        "Processor",
        cpus
    )

    memory = st.selectbox(
        "Storage",
        memories
    )

gpu = st.selectbox(
    "Graphics Card",
    gpus
)

os = st.selectbox(
    "Operating System",
    operating_systems
)

# ---------------- NUMERIC FEATURES ---------------- #

input_df.loc[0, "Inches"] = inches
input_df.loc[0, "Ram"] = ram
input_df.loc[0, "Weight"] = weight

# ---------------- ONE HOT ENCODING ---------------- #

activate(f"Company_{company}")

activate(f"TypeName_{laptop_type}")

activate(f"ScreenResolution_{screen}")

activate(f"Cpu_{cpu}")

activate(f"Memory_{memory}")

activate(f"Gpu_{gpu}")

activate(f"OpSys_{os}")

# ---------------- FEATURE ORDER ---------------- #

input_df = input_df.reindex(
    columns=feature_columns,
    fill_value=0
)

# ---------------- SCALE ONLY NUMERIC FEATURES ---------------- #

numerical_features = [
    "Inches",
    "Ram",
    "Weight"
]

input_scaled = input_df.copy()

input_scaled[numerical_features] = scaler.transform(
    input_scaled[numerical_features]
)
# ---------------- PREDICTION ---------------- #

st.markdown("<br>", unsafe_allow_html=True)

if st.button("💰 Predict Laptop Price"):

    try:

        # Ensure feature order matches training
        input_scaled = input_scaled[feature_columns]

        # Predict
        prediction = model.predict(input_scaled, verbose=0)

        # Model output in Euros
        predicted_price_euro = float(prediction[0][0])

        # Convert Euro to Indian Rupees
        eur_to_inr = 101
        predicted_price = predicted_price_euro * eur_to_inr

        st.success("✅ Prediction Completed Successfully!")

        st.markdown("## 💻 Estimated Laptop Price")

        st.metric(
            label="Predicted Price",
            value=f"₹ {predicted_price:,.2f}"
        )

        st.info("💡 This prediction is generated using your Artificial Neural Network model.")

    except Exception as e:
        st.error(f"Prediction Error: {e}")