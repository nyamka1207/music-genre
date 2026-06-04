import streamlit as st
import numpy as np
import pickle
import joblib
import os
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Genre Classifier",
    page_icon="🎵",
    layout="centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;800&family=DM+Sans:wght@300;400;500&display=swap');

  :root {
    --bg:      #0a0a0f;
    --surface: #13131a;
    --border:  #2a2a3a;
    --accent:  #c8f135;
    --text:    #e8e8f0;
    --muted:   #7a7a9a;
  }

  html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg) !important;
    color: var(--text) !important;
  }

  #MainMenu, footer, header { visibility: hidden; }
  .block-container { padding: 2.5rem 2rem 4rem; max-width: 680px; }

  .hero { text-align: center; padding: 2.5rem 0 1.5rem; margin-bottom: 0.5rem; }
  .hero-badge {
    display: inline-block; font-size: 0.7rem; font-weight: 500;
    letter-spacing: 0.18em; text-transform: uppercase;
    color: var(--accent); border: 1px solid var(--accent);
    border-radius: 100px; padding: 0.25rem 0.85rem; margin-bottom: 1.1rem;
  }
  .hero h1 {
    font-family: 'Syne', sans-serif; font-size: 2.6rem; font-weight: 800;
    line-height: 1.1; margin: 0 0 0.6rem; color: #fff;
  }
  .hero h1 span { color: var(--accent); }
  .hero p { font-size: 0.95rem; color: var(--muted); margin: 0; line-height: 1.6; }

  .card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 16px; padding: 1.8rem 1.8rem 1.4rem; margin-bottom: 1.2rem;
  }
  .card-title {
    font-family: 'Syne', sans-serif; font-size: 0.72rem; font-weight: 600;
    letter-spacing: 0.15em; text-transform: uppercase;
    color: var(--muted); margin-bottom: 1.3rem;
  }

  .stSlider > label { font-size: 0.88rem !important; font-weight: 500 !important; color: var(--text) !important; }
  .stSlider [data-baseweb="thumb"] { background: var(--accent) !important; border-color: var(--accent) !important; }
  .stSlider [data-baseweb="track-fill"] { background: var(--accent) !important; }

  .stButton > button {
    width: 100%; background: var(--accent) !important; color: #0a0a0f !important;
    font-family: 'Syne', sans-serif !important; font-weight: 700 !important;
    font-size: 0.95rem !important; border: none !important;
    border-radius: 10px !important; padding: 0.75rem 1.5rem !important;
    margin-top: 0.4rem;
  }
  .stButton > button:hover { opacity: 0.88 !important; }

  .result-banner {
    background: linear-gradient(135deg, #1a1f12 0%, #0f1a08 100%);
    border: 1px solid var(--accent); border-radius: 16px;
    padding: 1.8rem; text-align: center; margin-bottom: 1.2rem;
    animation: fadeSlide 0.45s ease;
  }
  @keyframes fadeSlide {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
  }
  .result-label {
    font-size: 0.72rem; letter-spacing: 0.15em; text-transform: uppercase;
    color: var(--accent); font-weight: 600; margin-bottom: 0.5rem;
  }
  .result-genre {
    font-family: 'Syne', sans-serif; font-size: 2.4rem;
    font-weight: 800; color: #fff; margin: 0; line-height: 1;
  }
  .result-confidence { font-size: 0.88rem; color: var(--muted); margin-top: 0.5rem; }
  .result-confidence strong { color: var(--accent); }

  /* Native progress bar recolour */
  .stProgress > div > div > div > div { background-color: var(--accent) !important; }

  .prob-genre-label { font-size: 0.85rem; font-weight: 500; margin-bottom: 0.1rem; }
  .prob-pct-label   { font-size: 0.78rem; color: var(--muted); text-align: right; }

  .info-box {
    background: #0f1620; border: 1px solid #1e3a5f; border-radius: 12px;
    padding: 1rem 1.2rem; font-size: 0.84rem; color: #7ab8e8;
    margin-bottom: 1rem; line-height: 1.6;
  }
  .info-box strong { color: #a8d4f5; }
  .err-box {
    background: #1f0f0f; border: 1px solid #5a2020; border-radius: 12px;
    padding: 1rem 1.2rem; font-size: 0.85rem; color: #e07070; margin-bottom: 1rem;
  }
</style>
""", unsafe_allow_html=True)

BAR_COLORS = [
    "#c8f135", "#7b61ff", "#ff6b6b", "#61d4ff",
    "#ffd166", "#06d6a0", "#ff9f40", "#c77dff",
    "#4cc9f0", "#f72585",
]

# ── Load or rebuild model ─────────────────────────────────────────────────────
@st.cache_resource
def load_model(path: str = "genre_knn.pkl"):
    if os.path.exists(path):
        try:
            obj = joblib.load(path)
        except Exception:
            with open(path, "rb") as f:
                obj = pickle.load(f)

        if isinstance(obj, KNeighborsClassifier):
            if obj.n_neighbors == 1:
                obj.set_params(n_neighbors=5, weights="distance")
            pipeline = Pipeline([("scaler", StandardScaler()), ("knn", obj)])
            return pipeline, "⚠️ Your model had **no feature scaler** — a `StandardScaler` was added automatically."

        return obj, None

    # Demo fallback
    import warnings
    from sklearn.datasets import make_classification
    warnings.warn("genre_knn.pkl not found — demo mode.")
    X_demo, y_raw = make_classification(
        n_samples=300, n_features=4, n_informative=4,
        n_redundant=0, n_classes=5, n_clusters_per_class=1, random_state=42
    )
    genre_names = np.array(["Pop", "Rock", "HipHop", "EDM", "Classical"])
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=11, weights="distance")),
    ])
    pipeline.fit(X_demo, genre_names[y_raw])
    return pipeline, "⚠️ `genre_knn.pkl` not found — running a **demo model**. Place your real model file next to this script."


model, model_warning = load_model()

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-badge">🎵 KNN · Music Intelligence</div>
  <h1>Detect your <span>Genre</span></h1>
  <p>Dial in your track's audio features and let the model<br>reveal the music genre hiding in the data.</p>
</div>
""", unsafe_allow_html=True)

if model_warning:
    st.markdown(f'<div class="info-box">{model_warning}</div>', unsafe_allow_html=True)

# ── Sliders ───────────────────────────────────────────────────────────────────
st.markdown('<div class="card"><div class="card-title">Audio Features</div>', unsafe_allow_html=True)

tempo        = st.slider("🥁  Tempo (BPM)",  min_value=40,  max_value=220, value=120, step=1)
energy       = st.slider("⚡  Energy",        min_value=0.0, max_value=1.0, value=0.5, step=0.01)
danceability = st.slider("💃  Danceability",  min_value=0.0, max_value=1.0, value=0.5, step=0.01)
acousticness = st.slider("🎸  Acousticness",  min_value=0.0, max_value=1.0, value=0.5, step=0.01)

st.markdown('</div>', unsafe_allow_html=True)

# ── Predict ───────────────────────────────────────────────────────────────────
if st.button("Classify Genre →"):
    features = np.array([[tempo, energy, danceability, acousticness]])

    try:
        genre = model.predict(features)[0]

        if hasattr(model, "predict_proba"):
            probs   = model.predict_proba(features)[0]
            classes = model.classes_
        else:
            classes = np.array([genre])
            probs   = np.array([1.0])

        order          = np.argsort(probs)[::-1]
        top_confidence = probs[order[0]] * 100

        # ── Result banner ─────────────────────────────────────────────────────
        st.markdown(f"""
        <div class="result-banner">
          <div class="result-label">Predicted Genre</div>
          <div class="result-genre">{genre}</div>
          <div class="result-confidence">Confidence: <strong>{top_confidence:.1f}%</strong></div>
        </div>
        """, unsafe_allow_html=True)

        # ── Probability breakdown — native Streamlit (no raw HTML) ────────────
        st.markdown("**Probability Breakdown**")
        st.markdown("---")

        for rank, idx in enumerate(order):
            g   = classes[idx]
            pct = float(probs[idx])
            col = BAR_COLORS[rank % len(BAR_COLORS)]

            left, right = st.columns([5, 1])
            with left:
                st.markdown(
                    f"<div class='prob-genre-label' style='{'color:#c8f135;font-weight:700;' if rank == 0 else ''}'>{g}</div>",
                    unsafe_allow_html=True,
                )
                st.progress(pct)
            with right:
                st.markdown(
                    f"<div class='prob-pct-label' style='margin-top:1.6rem;'>{pct*100:.0f}%</div>",
                    unsafe_allow_html=True,
                )

    except Exception as e:
        st.markdown(f'<div class="err-box">Prediction error: {e}</div>', unsafe_allow_html=True)