import streamlit as st
import joblib
import os
from src.preprocess import combine_title_and_text

st.set_page_config(page_title="VeriTruth AI - Fake News Detector", page_icon="🛡️", layout="centered")

st.title("🛡️ VeriTruth AI - Fake News Detector")
st.write("Analyze any news article or headline for NLP authenticity verification.")

@st.cache_resource
def load_ml_models():
    model = joblib.load(os.path.join("models", "best_model.joblib"))
    vectorizer = joblib.load(os.path.join("models", "tfidf_vectorizer.joblib"))
    return model, vectorizer

model, vectorizer = load_ml_models()

title = st.text_input("Article Headline / Title (Optional)", placeholder="e.g. India launches Chandrayaan-3...")
text = st.text_area("Article Body Text", placeholder="Paste the news article text here...", height=180)

if st.button("Analyze Authenticity", type="primary"):
    if not text.strip() and not title.strip():
        st.warning("Please enter some text to analyze.")
    else:
        cleaned = combine_title_and_text(title, text)
        vec = vectorizer.transform([cleaned])
        pred = model.predict(vec)[0]
        
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(vec)[0]
            real_prob = float(probs[1]) * 100
            fake_prob = float(probs[0]) * 100
        else:
            real_prob = 90.0 if pred == 1 else 10.0
            fake_prob = 100.0 - real_prob
            
        if pred == 1:
            st.success(f"✅ REAL & LEGITIMATE NEWS (Real Confidence: {real_prob:.1f}%)")
        else:
            st.error(f"🚨 FAKE / SUSPICIOUS NEWS (Fake Confidence: {fake_prob:.1f}%)")

        st.progress(int(real_prob))
        st.caption(f"Real Probability: {real_prob:.1f}% | Fake Probability: {fake_prob:.1f}%")
