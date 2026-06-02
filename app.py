import streamlit as st
import pandas as pd
import joblib
import numpy as np

# ----------------------------
# Page Configuration
# ----------------------------
st.set_page_config(
    page_title="Music Genre Predictor",
    page_icon="🎵",
    layout="centered"
)

# ----------------------------
# Custom CSS
# ----------------------------
st.markdown("""
<style>
.main {
    padding-top: 2rem;
}
.stButton > button {
    width: 100%;
    border-radius: 10px;
    height: 3rem;
    font-size: 18px;
}
.genre-box {
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    background-color: #f0f2f6;
    margin-top: 20px;
}
</style>
""", unsafe_allow_html=True)

# ----------------------------
# Load Model
# ----------------------------
@st.cache_resource
def load_model():
    return joblib.load("genre_knn.pkl")

model = load_model()

# ----------------------------
# Header
# ----------------------------
st.title("🎵 Music Genre Predictor")
st.write(
    "Adjust the audio features below and predict the most likely music genre."
)

# ----------------------------
# Input Sliders
# ----------------------------
with st.form("prediction_form"):

    tempo = st.slider(
        "Tempo (BPM)",
        min_value=40,
        max_value=220,
        value=120
    )

    energy = st.slider(
        "Energy",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.01
    )

    danceability = st.slider(
        "Danceability",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.01
    )

    acousticness = st.slider(
        "Acousticness",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.01
    )

    submit = st.form_submit_button("Predict Genre")

# ----------------------------
# Prediction
# ----------------------------
if submit:

    features = np.array([
        [tempo, energy, danceability, acousticness]
    ])

    prediction = model.predict(features)[0]

    st.markdown(
        f"""
        <div class="genre-box">
            <h2>Predicted Genre</h2>
            <h1>🎧 {prediction}</h1>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Probability predictions
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)[0]

        prob_df = pd.DataFrame({
            "Genre": model.classes_,
            "Probability": probs
        }).sort_values(
            by="Probability",
            ascending=False
        )

        st.subheader("Genre Probabilities")

        st.bar_chart(
            prob_df.set_index("Genre")["Probability"]
        )

        st.dataframe(
            prob_df.style.format({
                "Probability": "{:.2%}"
            }),
            use_container_width=True
        )
        