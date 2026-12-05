import os
import json
import pandas as pd
import psycopg2
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (recall_score, precision_score, f1_score,
                             roc_auc_score, confusion_matrix)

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

X = df[FEATURES]
y = df[TARGET]

# Стратифицированное разделение: доля отказов в train и test одинаковая
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Baseline: логистическая регрессия с весами классов (ответ дисбалансу 3,39%)
model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=1000,
                               random_state=42)),
])
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

metrics = {
    "recall": round(recall_score(y_test, y_pred), 3),
    "precision": round(precision_score(y_test, y_pred), 3),
    "f1": round(f1_score(y_test, y_pred), 3),
    "roc_auc": round(roc_auc_score(y_test, y_prob), 3),
}

print("=" * 50)
print("BASELINE: LogisticRegression (class_weight=balanced)")
print("=" * 50)
print(f"Train: {len(X_train)}, Test: {len(X_test)}")
print(f"Failures in test: {y_test.sum()} ({y_test.mean()*100:.2f}%)")
print(json.dumps(metrics, indent=2))
print("\nConfusion matrix (rows: real 0/1, cols: predicted 0/1):")
print(confusion_matrix(y_test, y_pred))
