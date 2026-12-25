import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

DATA_PATH = "data/crop_recommendation.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def train_and_evaluate():
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset shape: {df.shape}")
    print(f"Missing values:\n{df.isnull().sum()}\n")

    features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    X = df[features]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 1. Baseline: Decision Tree
    dt_model = DecisionTreeClassifier(max_depth=12, random_state=42)
    dt_model.fit(X_train, y_train)
    dt_acc = accuracy_score(y_test, dt_model.predict(X_test))
    print(f"Decision Tree Test Accuracy: {dt_acc:.4f}")

    # 2. Final Model: Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_preds)
    cv_scores = cross_val_score(rf_model, X, y, cv=5)

    print(f"Random Forest Test Accuracy: {rf_acc:.4f}")
    print(f"5-Fold CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    print("\nClassification Report (Random Forest):")
    print(classification_report(y_test, rf_preds))

    # Save model & feature metadata
    artifact = {
        "model": rf_model,
        "features": features,
        "classes": rf_model.classes_.tolist(),
        "feature_importances": dict(zip(features, rf_model.feature_importances_.tolist()))
    }
    model_path = os.path.join(MODEL_DIR, "cropsage_rf.joblib")
    joblib.dump(artifact, model_path)
    print(f"\nModel artifact saved to: {model_path}")

if __name__ == "__main__":
    train_and_evaluate()