import os
import cv2
import numpy as np
import joblib
import streamlit as st
from PIL import Image
from skimage.feature import hog

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
LABELS     = {0: "Cat", 1: "Dog"}
EMOJIS     = {0: "🐱", 1: "🐶"}
COLORS     = {0: "#7eb8f7", 1: "#f4a460"}

st.set_page_config(
    page_title="SVM Dogs vs Cats",
    page_icon="🐾",
    layout="centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #1e1e2e; }
[data-testid="stHeader"]           { background: transparent; }
section[data-testid="stSidebar"]   { background: #2a2a3e; }
h1, h2, h3, p, label, span        { color: #cdd6f4 !important; }

.result-card {
    background: #2a2a3e;
    border: 1px solid #45475a;
    border-radius: 12px;
    padding: 24px;
    text-align: center;
    margin-top: 16px;
}
.result-label {
    font-size: 3rem;
    font-weight: 800;
    margin: 0;
}
.result-sub {
    font-size: 0.95rem;
    color: #6c7086 !important;
    margin-top: 4px;
}
.conf-bar-bg {
    background: #45475a;
    border-radius: 8px;
    height: 12px;
    margin: 12px auto;
    width: 80%;
}
.conf-bar-fill {
    border-radius: 8px;
    height: 12px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading model…")
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


def preprocess(img_pil, img_size):
    img = np.array(img_pil.convert("RGB"))
    img = cv2.resize(img, (img_size, img_size))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )
    return features.astype(np.float32)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🐾 SVM Classifier")
    st.markdown("Binary image classifier trained with a **Support Vector Machine** (RBF kernel) on HOG features.")

    bundle = load_model()
    if bundle:
        st.success("Model loaded")
        acc = bundle.get("accuracy", None)
        if acc:
            st.metric("Training accuracy", f"{acc*100:.1f}%")
        svm = bundle["svm"]
        st.caption(f"Kernel: {svm.kernel}  |  C: {svm.C}")
        st.caption(f"Support vectors: {svm.support_vectors_.shape[0]}")
    else:
        st.error("model.pkl not found. Run `train_for_deploy.py` first.")

    st.divider()
    st.markdown("**How it works**")
    st.markdown("""
1. Image resized to 64 × 64
2. HOG features extracted
3. StandardScaler normalizes
4. SVM predicts Cat or Dog
""")

# ── Main ──────────────────────────────────────────────────────────────────────
st.title("Dogs vs Cats  —  SVM Classifier")
st.markdown("Upload a photo of a dog or cat and the SVM will classify it.")

uploaded = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
    label_visibility="collapsed",
)

if uploaded is not None and bundle is not None:
    img_pil = Image.open(uploaded)

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.image(img_pil, caption="Uploaded image", use_container_width=True)

    with col2:
        with st.spinner("Classifying…"):
            features = preprocess(img_pil, bundle["img_size"])
            X        = bundle["scaler"].transform(features.reshape(1, -1))
            pred     = bundle["svm"].predict(X)[0]
            proba    = bundle["svm"].predict_proba(X)[0]
            conf     = float(proba[pred])

        label = LABELS[pred]
        emoji = EMOJIS[pred]
        color = COLORS[pred]
        pct   = int(conf * 100)
        bar_w = int(80 * conf)

        st.markdown(f"""
<div class="result-card">
  <div style="font-size:5rem">{emoji}</div>
  <p class="result-label" style="color:{color}">{label}</p>
  <p class="result-sub">Confidence: {pct}%</p>
  <div class="conf-bar-bg">
    <div class="conf-bar-fill" style="width:{bar_w}%;background:{color}"></div>
  </div>
  <p class="result-sub">SVM · RBF kernel · HOG features</p>
</div>
""", unsafe_allow_html=True)

        st.divider()
        c1, c2 = st.columns(2)
        c1.metric("Cat probability",  f"{proba[0]*100:.1f}%")
        c2.metric("Dog probability",  f"{proba[1]*100:.1f}%")

elif uploaded is not None and bundle is None:
    st.error("Model not loaded. Run `python train_for_deploy.py` first.")

else:
    st.markdown("""
<div style="border:2px dashed #45475a;border-radius:12px;padding:48px;
            text-align:center;color:#6c7086;margin-top:16px">
  <div style="font-size:3rem">🐾</div>
  <p>Upload a cat or dog image above to get started</p>
</div>
""", unsafe_allow_html=True)
