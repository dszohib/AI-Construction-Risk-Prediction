from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()

delay_model = joblib.load("delay_model.pkl")
cost_model = joblib.load("cost_model.pkl")
scaler = joblib.load("scaler.pkl")

class Project(BaseModel):
    features: list

@app.post("/predict")
def predict(project: Project):
    data = scaler.transform([project.features])

    delay = delay_model.predict(data)[0]
    cost = cost_model.predict(data)[0]

    return {
        "delay_risk": int(delay),
        "estimated_cost_overrun_percent": float(cost)
    }