from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

# Initialize FastAPI app
app = FastAPI(title="AutoGenie ML Inference API")

# Load trained ML model
model = joblib.load("maintenance_model.pkl")

# Define input schema (IMPORTANT)
class VehicleData(BaseModel):
    engine_temp: float
    rpm: float
    load: float
    wear: float

# Root endpoint (optional)
@app.get("/")
def root():
    return {"message": "AutoGenie ML API is running"}

# Prediction endpoint
@app.post("/predict")
def predict(data: VehicleData):
    # Convert input data to DataFrame
    input_df = pd.DataFrame([{
        "engine_temp": data.engine_temp,
        "rpm": data.rpm,
        "load": data.load,
        "wear": data.wear
    }])

    # Model prediction
    prediction = model.predict(input_df)[0]

    # Convert to business-friendly output
    risk = "HIGH" if prediction == 1 else "LOW"

    return {
        "failure": int(prediction),
        "risk": risk
    }