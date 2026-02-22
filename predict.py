import joblib
import numpy as np

delay_model = joblib.load("delay_model.pkl")
cost_model = joblib.load("cost_model.pkl")
scaler = joblib.load("scaler.pkl")

def predict_project(features):
    scaled = scaler.transform([features])

    delay = delay_model.predict(scaled)[0]
    cost = cost_model.predict(scaled)[0]

    return {
        "delay_risk": int(delay),
        "estimated_cost_overrun_percent": float(cost)
    }