# app.py (top level)
import streamlit as st
from PIL import Image
from src.inference_utils import load_image_model, predict_pil
from src.predict_text import load_text_model, predict_text_topk
from src.treatment_map import get_treatment_for_label

# page config
st.set_page_config(page_title="PlantDocBot — Unified", layout="wide", page_icon="🌿")

st.markdown("""
<style>
.section { background: #fff; padding: 18px; border-radius: 10px; box-shadow: 0 2px 6px rgba(0,0,0,0.06); }
.title { font-size:28px; font-weight:700; color:#0B5345; }
.subtitle { color:#2E86C1; margin-bottom: 12px; }
.small-muted { color: #6c757d; font-size:13px; }
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='title'>🌱 PlantDocBot — Image + Symptom Diagnosis</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Upload an image or describe symptoms. Fusion of CNN + DistilBERT provides final recommendation.</div>", unsafe_allow_html=True)

@st.cache_resource
def load_all():
    img_model, img_class_map = load_image_model()
    tok, text_model, id2label = load_text_model()
    return img_model, img_class_map, tok, text_model, id2label

img_model, img_class_map, tokenizer, text_model, id2label = load_all()

def format_label(raw: str) -> str:
    """Normalize label string for display: replace underscores -> title case."""
    if raw is None:
        return ""
    s = str(raw)
    # Some label sources might be id2label values already humanized; still handle underscores
    return s.replace("_", " ").title()

col1, col2 = st.columns([1.2, 1])

# IMAGE PANEL
with col1:
    st.markdown("<div class='section'>", unsafe_allow_html=True)
    st.subheader("🖼 Image-Based Diagnosis")
    uploaded = st.file_uploader("Upload leaf image", type=["jpg","jpeg","png"])
    img_preds = []
    if uploaded:
        pil = Image.open(uploaded).convert("RGB")
        st.image(pil, caption="Uploaded image", width=420)
        with st.spinner("Running image model..."):
            raw_img_preds = predict_pil(pil, img_model, img_class_map, topk=3)
        st.write("**Top image predictions:**")
        for lbl, p in raw_img_preds:
            st.write(f"- {format_label(lbl)} — {p:.3f}")
            img_preds.append((lbl, p))
    st.markdown("</div>", unsafe_allow_html=True)

# TEXT PANEL
with col2:
    st.markdown("<div class='section'>", unsafe_allow_html=True)
    st.subheader("✏️ Symptom-Based Diagnosis")
    symptoms = st.text_area("Describe symptoms (e.g. 'yellow spots with brown centers')", height=170)
    text_preds = []
    if st.button("Analyze symptoms"):
        if not symptoms.strip():
            st.warning("Please enter symptoms.")
        else:
            with st.spinner("Running text model..."):
                txt_topk = predict_text_topk(symptoms, tokenizer, text_model, id2label, topk=3)
            st.write("**Top text predictions:**")
            for lbl, p in txt_topk:
                st.write(f"- {format_label(lbl)} — {p:.3f}")
                text_preds.append((lbl, p))
    st.markdown("</div>", unsafe_allow_html=True)

# FUSION & TREATMENT
st.markdown("<div class='section'>", unsafe_allow_html=True)
st.subheader("🎯 Final Decision (Fusion)")

# Fusion logic: weighted sum (image strong, text supplementary) — adjust alpha as needed
alpha = 0.65
scores = {}

# add image probs
for lbl, p in img_preds:
    scores.setdefault(lbl, 0.0)
    scores[lbl] += alpha * p

# add top text class as boost using its probability scaled
if text_preds:
    # text_preds contains (label, prob) topk. we add (1-alpha)*prob to those classes
    for lbl, p in text_preds:
        scores.setdefault(lbl, 0.0)
        scores[lbl] += (1.0 - alpha) * p

if scores:
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    st.write("**Ranked results (fusion):**")
    for lbl, score in ranked[:6]:
        st.write(f"- {format_label(lbl)} — {score:.3f}")

    final_label = ranked[0][0]
    st.markdown(f"## ✅ Final predicted disease: {format_label(final_label)}")
    treatment = get_treatment_for_label(final_label)
    st.markdown("### 🩺 Recommended treatment")
    st.info(treatment)
else:
    st.info("Upload image or run symptom analysis to produce diagnosis.")
st.markdown("</div>", unsafe_allow_html=True)
