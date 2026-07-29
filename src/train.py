import os
import sys
import json
import joblib
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from src.dataset import load_or_create_dataset
from src.preprocess import combine_title_and_text

def train_and_evaluate_models():
    print("=" * 65)
    print("   STATE-OF-THE-ART FAKE NEWS DETECTION - ML ENSEMBLE PIPELINE   ")
    print("=" * 65)

    # 1. Load Dataset
    print("[1/5] Loading Corpus Dataset...")
    df = load_or_create_dataset()
    print(f"      Corpus size: {len(df)} articles ({sum(df['label'] == 1)} Real, {sum(df['label'] == 0)} Fake)")

    # 2. Text Preprocessing
    print("[2/5] Cleaning and Normalizing Text Features...")
    df['processed_text'] = df.apply(lambda row: combine_title_and_text(row['title'], row['text']), axis=1)

    X = df['processed_text']
    y = df['label']

    # 3. Train-Test Split & Sublinear TF-IDF Feature Extraction
    print("[3/5] Extracting Sublinear TF-IDF (1,2) N-Gram Feature Vectors...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=10000,
        min_df=1
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # 4. Model Training & Evaluation
    print("[4/5] Training Classifiers & Calibrated Ensemble...")
    
    # Base Classifiers
    clf_pac = CalibratedClassifierCV(PassiveAggressiveClassifier(C=0.5, max_iter=1000, random_state=42), method='sigmoid')
    clf_lr = LogisticRegression(C=2.0, max_iter=1000, random_state=42)
    clf_nb = MultinomialNB(alpha=0.1)
    clf_rf = RandomForestClassifier(n_estimators=100, random_state=42)

    # Soft-Voting Ensemble Classifier (combines top 4 models)
    ensemble_clf = VotingClassifier(
        estimators=[
            ('pac', clf_pac),
            ('lr', clf_lr),
            ('nb', clf_nb),
            ('rf', clf_rf)
        ],
        voting='soft',
        weights=[3, 3, 2, 2]
    )

    models_to_evaluate = {
        "Passive Aggressive": clf_pac,
        "Logistic Regression": clf_lr,
        "Multinomial Naive Bayes": clf_nb,
        "Random Forest": clf_rf,
        "Soft Voting Ensemble": ensemble_clf
    }

    metrics_summary = {}
    best_f1 = -1.0
    best_model_name = None
    best_model_obj = None

    for name, clf in models_to_evaluate.items():
        clf.fit(X_train_tfidf, y_train)
        y_pred = clf.predict(X_test_tfidf)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        cm = confusion_matrix(y_test, y_pred).tolist()

        metrics_summary[name] = {
            "accuracy": round(acc * 100, 2),
            "precision": round(prec * 100, 2),
            "recall": round(rec * 100, 2),
            "f1_score": round(f1 * 100, 2),
            "confusion_matrix": cm
        }

        print(f"      -> {name:<23}: Accuracy={acc*100:.2f}% | F1={f1*100:.2f}%")

        if f1 >= best_f1:
            best_f1 = f1
            best_model_name = name
            best_model_obj = clf

    print(f"\n[*] Champion Model Selected: '{best_model_name}' (F1 Score: {best_f1*100:.2f}%)")

    # 5. Save Artifacts
    print("[5/5] Saving Champion Model & TF-IDF Vectorizer...")
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)

    joblib.dump(best_model_obj, os.path.join(models_dir, "best_model.joblib"))
    joblib.dump(vectorizer, os.path.join(models_dir, "tfidf_vectorizer.joblib"))

    meta_info = {
        "best_model_name": best_model_name,
        "models_performance": metrics_summary,
        "dataset_info": {
            "total_samples": len(df),
            "train_samples": len(X_train),
            "test_samples": len(X_test)
        }
    }

    with open(os.path.join(models_dir, "metrics.json"), "w") as f:
        json.dump(meta_info, f, indent=4)

    print("=" * 65)
    print("           MODEL RETRAINING COMPLETED SUCCESSFULLY!             ")
    print("=" * 65)

if __name__ == "__main__":
    train_and_evaluate_models()
