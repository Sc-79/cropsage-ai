import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="CropSage AI API", version="1.0.0")

# Load trained model artifact at startup
try:
    artifact = joblib.load("models/cropsage_rf.joblib")
    model = artifact["model"]
    features = artifact["features"]
    classes = artifact["classes"]
    feature_importances = artifact["feature_importances"]
except Exception as e:
    model = None
    print(f"Warning: Model not loaded yet. Error: {e}")

class SoilInput(BaseModel):
    N: float = Field(..., ge=0, le=200, description="Nitrogen content in soil")
    P: float = Field(..., ge=0, le=200, description="Phosphorus content in soil")
    K: float = Field(..., ge=0, le=250, description="Potassium content in soil")
    temperature: float = Field(..., ge=0, le=55, description="Temperature in Celsius")
    humidity: float = Field(..., ge=0, le=100, description="Relative humidity in %")
    ph: float = Field(..., ge=0, le=14, description="Soil pH value")
    rainfall: float = Field(..., ge=0, le=400, description="Rainfall in mm")

@app.get("/")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}

@app.get("/feature-importance")
def get_feature_importance():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return feature_importances

@app.post("/predict")
def predict_crop(data: SoilInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    input_array = np.array([[
        data.N, data.P, data.K, data.temperature,
        data.humidity, data.ph, data.rainfall
    ]])

    probs = model.predict_proba(input_array)[0]
    top_indices = np.argsort(probs)[::-1][:3]

    recommendations = [
        {"crop": classes[i], "confidence": round(float(probs[i]) * 100, 2)}
        for i in top_indices
    ]

    return {
        "best_crop": recommendations[0]["crop"],
        "confidence": recommendations[0]["confidence"],
        "top_3_recommendations": recommendations
    }