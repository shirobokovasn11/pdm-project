import os
import json
import joblib
import pandas as pd
import psycopg2
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (recall_score, precision_score, f1_score,
                             roc_auc_score, confusion_matrix)
import mlflow

def get_conn():
    return psycopg2.connect(
        host="127.0.0.1", port=5433, dbname="pdm_project",
        user="postgres", password=os.environ["PGPASSWORD"],
    )

engine = create_engine("postgresql+psycopg2://", creator=get_conn)
df = pd.read_sql("SELECT * FROM features.ai4i2020", engine)

FEATURES = ["air_temp_k", "process_temp_k", "rotational_speed_rpm",
            "torque_nm", "tool_wear_min", "temp_diff_k", "power_kw", "type_code"]
TARGET = "machine_failure"
THRESHOLD = 0.04

X, y = df[FEATURES], df[TARGET]
X_train, X_tmp, y_train, y_tmp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp)

# Финальная модель: дообучаем на train + val (данные для порога уже использованы)
model = GradientBoostingClassifier(random_state=42)
model.fit(pd.concat([X_train, X_val]), pd.concat([y_train, y_val]))

test_prob = model.predict_proba(X_test)[:, 1]
pred = (test_prob >= THRESHOLD).astype(int)

metrics = {
    "recall": round(recall_score(y_test, pred), 3),
    "precision": round(precision_score(y_test, pred), 3),
    "f1": round(f1_score(y_test, pred), 3),
    "roc_auc": round(roc_auc_score(y_test, test_prob), 3),
}

os.makedirs("models", exist_ok=True)
joblib.dump({"model": model, "threshold": THRESHOLD, "features": FEATURES},
            "models/final_model.joblib")

meta = {"model": "GradientBoostingClassifier", "threshold": THRESHOLD,
        "trained_on": "train+val (8000 rows)", "metrics_on_test": metrics}
with open("models/model_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print("=" * 60)
print("FINAL MODEL: GradientBoostingClassifier, threshold=0.04")
print(f"Metrics on test: {json.dumps(metrics)}")
print(f"Confusion matrix: {confusion_matrix(y_test, pred).tolist()}")
print("Saved: models/final_model.joblib, models/model_meta.json")
