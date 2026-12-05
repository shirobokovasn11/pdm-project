# -*- coding: utf-8 -*-
"""Предсказание отказа оборудования по сырым показателям датчиков."""

from pathlib import Path
import joblib
import pandas as pd

MODEL_PATH = Path(r"C:\pdm-project\src\models\failure_model.joblib")
FEATURES = [
    "air_temp_k", "process_temp_k", "rotational_speed_rpm",
    "torque_nm", "tool_wear_min",
    "temp_diff_k", "power_kw",
    "type_H", "type_L", "type_M",
]

_bundle = None

def _load():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)
    return _bundle

def predict_failure(air_temp_k, process_temp_k, rotational_speed_rpm,
                    torque_nm, tool_wear_min, product_type):
    """Возвращает словарь с вероятностью отказа и решением."""
    bundle = _load()
    model, threshold = bundle["model"], bundle["threshold"]

    row = pd.DataFrame([{
        "air_temp_k": air_temp_k,
        "process_temp_k": process_temp_k,
        "rotational_speed_rpm": rotational_speed_rpm,
        "torque_nm": torque_nm,
        "tool_wear_min": tool_wear_min,
        "temp_diff_k": process_temp_k - air_temp_k,
        "power_kw": torque_nm * rotational_speed_rpm * 2 * 3.141592653589793 / 60000,
        "type_H": 1 if product_type == "H" else 0,
        "type_L": 1 if product_type == "L" else 0,
        "type_M": 1 if product_type == "M" else 0,
    }])[FEATURES]

    proba = float(model.predict_proba(row)[0, 1])
    return {
        "failure_probability": round(proba, 4),
        "threshold": threshold,
        "predicted_failure": bool(proba >= threshold),
    }

if __name__ == "__main__":
    # Демонстрационные проверки: три характерных случая
    cases = [
        ("Штатный режим",       298.1, 308.6, 1551, 42.8,   0, "L"),
        ("Износ инструмента",   298.4, 308.4, 1400, 40.0, 215, "M"),
        ("Перегрев и перегруз", 301.5, 311.0, 1300, 65.0, 180, "M"),
    ]
    for name, *args in cases:
        result = predict_failure(*args)
        verdict = "ОТКАЗ" if result["predicted_failure"] else "норма"
        print(f"{name}: P={result['failure_probability']} -> {verdict}")