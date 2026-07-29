import os
import json
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify

from src.preprocess import combine_title_and_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

# Global paths
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.joblib")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "models", "metrics.json")

# Load saved ML model and vectorizer
best_model = None
vectorizer = None
metrics_data = {}

def load_artifacts():
    global best_model, vectorizer, metrics_data
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        best_model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            metrics_data = json.load(f)

# Load artifacts on start
load_artifacts()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if best_model is None or vectorizer is None:
        return jsonify({"error": "ML Model artifacts not found. Please train model first."}), 500

    data = request.get_json(silent=True) or request.form
    title = data.get("title", "").strip()
    text = data.get("text", "").strip()

    if not title and not text:
        return jsonify({"error": "Please provide a headline title or article text to analyze."}), 400

    full_text = f"{title} {text}".strip()

    # Step 1: Preprocess input
    cleaned_input = combine_title_and_text(title, text)

    if not cleaned_input:
        return jsonify({"error": "Input text contained no valid words after preprocessing."}), 400

    # Step 2: TF-IDF Transformation
    input_vector = vectorizer.transform([cleaned_input])

    # Step 3: Pure Machine Learning Ensemble Prediction & Calibrated Probability
    prediction = int(best_model.predict(input_vector)[0])
    
    if hasattr(best_model, "predict_proba"):
        probabilities = best_model.predict_proba(input_vector)[0]
        real_prob = float(probabilities[1])
        fake_prob = float(probabilities[0])
    else:
        real_prob = 0.90 if prediction == 1 else 0.10
        fake_prob = 1.0 - real_prob

    confidence = real_prob if prediction == 1 else fake_prob

    # Step 4: Key Term Extraction (Top TF-IDF features present in input)
    feature_names = np.array(vectorizer.get_feature_names_out())
    input_tfidf = input_vector.toarray()[0]
    nonzero_indices = input_tfidf.nonzero()[0]
    
    sorted_keywords = sorted([(feature_names[i], input_tfidf[i]) for i in nonzero_indices], 
                             key=lambda x: x[1], reverse=True)[:10]
    keywords = [kw[0] for kw in sorted_keywords]

    # Label formatting
    label = "Real News" if prediction == 1 else "Fake / Suspicious News"
    risk_level = "High Authenticity" if prediction == 1 and confidence >= 0.7 else (
        "Moderate Authenticity" if prediction == 1 else (
            "High Suspicion / Fraud Risk" if confidence >= 0.7 else "Moderate Suspicion"
        )
    )

    return jsonify({
        "status": "success",
        "prediction": label,
        "is_real": bool(prediction == 1),
        "confidence": round(confidence * 100, 1),
        "real_probability": round(real_prob * 100, 1),
        "fake_probability": round(fake_prob * 100, 1),
        "risk_level": risk_level,
        "model_used": metrics_data.get("best_model_name", "Soft Voting ML Ensemble"),
        "key_terms": keywords,
        "word_count": len(full_text.split())
    })

@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    return jsonify(metrics_data)

@app.route("/api/samples", methods=["GET"])
def get_samples():
    samples = [
        {
            "id": 1,
            "type": "real",
            "title": "Federal Reserve Holds Interest Rates Steady Amid Inflation Data",
            "text": "WASHINGTON (Reuters) - The Federal Reserve announced today that it will maintain current benchmark interest rates following the latest consumer price index release. Central bank officials stated that economic indicators suggest moderate growth while inflation remains near target levels."
        },
        {
            "id": 2,
            "type": "fake",
            "title": "Free 5G Smartphones for Every Citizen Starting Next Month",
            "text": "Reports circulating online claim the government has announced a nationwide program offering free 5G smartphones and unlimited data plans to all citizens. Users are urged to register immediately on an unofficial link to claim their devices. However, no official government notification or verified announcement has been released regarding the program."
        },
        {
            "id": 3,
            "type": "real",
            "title": "NASA Webb Space Telescope Identifies Atmospheric Water Vapor on Exoplanet",
            "text": "WASHINGTON (AP) - Astronomers using the James Webb Space Telescope have detected evidence of water vapor in the atmosphere of a rocky exoplanet orbiting an M-dwarf star. The discovery represents a major milestone in exoplanet atmospheric spectroscopy."
        },
        {
            "id": 4,
            "type": "fake",
            "title": "Miracle Fruit Cures All Diseases in 24 Hours Doctors Don't Want You to Know!",
            "text": "Big Pharma is trying to BAN this incredible exotic fruit discovered in the Amazon jungle that instantly cures diabetes, cancer, and heart disease overnight. Order your secret pills now before secret agents erase this website!"
        }
    ]
    return jsonify(samples)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
