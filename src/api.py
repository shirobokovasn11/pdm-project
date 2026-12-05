import os
import joblib
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                          "models", "final_model.joblib")
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
threshold = bundle["threshold"]
features = bundle["features"]

app = FastAPI(title="PDM Failure Prediction API",
              description="Предсказание отказа станка (AI4I 2020)")


class MachineReading(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float
    type: str  # L, M или H


TYPE_CODE = {"L": 0, "M": 1, "H": 2}


@app.get("/health")
def health():
    return {"status": "ok", "model": "GradientBoostingClassifier",
            "threshold": threshold}


@app.post("/predict")
def predict(reading: MachineReading):
    if reading.type not in TYPE_CODE:
        return {"error": "type must be one of: L, M, H"}

    td = reading.process_temp_k - reading.air_temp_k
    power = reading.torque_nm * reading.rotational_speed_rpm * 2 * 3.14159265 / 60 / 1000
    row = [[reading.air_temp_k, reading.process_temp_k,
            reading.rotational_speed_rpm, reading.torque_nm,
            reading.tool_wear_min, td, power, TYPE_CODE[reading.type]]]

    prob = float(model.predict_proba(row)[0][1])
    return {
        "failure_probability": round(prob, 4),
        "failure_predicted": bool(prob >= threshold),
        "threshold": threshold,
    }
