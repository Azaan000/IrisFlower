import streamlit as st
import numpy as np
import joblib
import os

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="🌸 Iris Flower Classifier",
    page_icon="🌸",
    layout="centered"
)

# ---------------- LOAD MODEL ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "data", "iris_model.pkl")
model = joblib.load(model_path)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
body {
    background-color: #000000;
}
.main {
    background-color: #000000;
    color: #ffffff;
}

/* Headings */
h1, h2, h3 {
    color: #ff4da6;
    text-align: center;
}

/* Cards */
.card {
    background: #0b0b0b;
    padding: 25px;
    border-radius: 16px;
    box-shadow: 0 0 18px rgba(255, 77, 166, 0.6);
    margin-bottom: 25px;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #ff4da6, #ff1a8c);
    color: black;
    font-size: 18px;
    border-radius: 12px;
    padding: 10px 30px;
    border: none;
}
.stButton > button:hover {
    background: linear-gradient(90deg, #ff1a8c, #ff4da6);
    color: white;
}

/* Sliders */
.stSlider > div {
    color: #ff4da6;
}

/* Progress bar */
.stProgress > div > div {
    background-color: #ff4da6;
}

/* Footer */
.footer {
    text-align: center;
    color: #999999;
    margin-top: 30px;
}
/* Sidebar background */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #ff4da6, #ff1a8c);
    color: black;
}

/* Sidebar text */
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label {
    color: black !important;
}

/* Sidebar sliders */
section[data-testid="stSidebar"] .stSlider > div {
    color: black;
}

/* Sidebar buttons */
section[data-testid="stSidebar"] .stButton > button {
    background-color: black;
    color: #ff4da6;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.markdown("<h1>🌸 Iris Flower Prediction 🌸</h1>", unsafe_allow_html=True)
st.markdown("<h3>Machine Learning</h3>", unsafe_allow_html=True)

st.write("---")

# ---------------- INPUT CARD ----------------
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("🌺 Enter Flower Measurements")

sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.5)
sepal_width  = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.0)
petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 4.0)
petal_width  = st.slider("Petal Width (cm)", 0.1, 2.5, 1.3)

st.markdown("</div>", unsafe_allow_html=True)

# ---------------- PREDICTION ----------------
if st.button("🌸 Predict Flower Species"):
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]

    species = ["Setosa 🌱", "Versicolor 🌼", "Virginica 🌸"]

    st.write("---")
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("🌸 Prediction Result")

    st.markdown(
        f"<h2 style='color:#ff4da6; text-shadow:0px 0px 12px #ff4da6;'>{species[prediction]}</h2>",
        unsafe_allow_html=True
    )

    st.subheader("📊 Prediction Confidence")
    st.progress(float(np.max(probabilities)))

    for i, prob in enumerate(probabilities):
        st.write(f"**{species[i]}** : {prob:.2f}")

    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- FOOTER ----------------
st.markdown(
    "<div class='footer'>Iris Flower</div>",
    unsafe_allow_html=True
)
