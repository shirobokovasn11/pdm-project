import os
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

X, y = df[FEATURES], df[TARGET]

# train 60% / val 20% / test 20%: порог подбираем на val, метрики считаем на test
X_train, X_tmp, y_train, y_tmp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp)

model = GradientBoostingClassifier(random_state=42)
model.fit(X_train, y_train)
val_prob = model.predict_proba(X_val)[:, 1]

# Перебираем пороги: цель — recall не ниже 0,90, при этом максимум precision
best_thr, best_prec = 0.5, -1.0
for thr in [round(t, 3) for t in [x / 200 for x in range(1, 100)]]:
    pred = (val_prob >= thr).astype(int)
    rec = recall_score(y_val, pred, zero_division=0)
    prec = precision_score(y_val, pred, zero_division=0)
    if rec >= 0.90 and prec > best_prec:
        best_thr, best_prec = thr, prec

test_prob = model.predict_proba(X_test)[:, 1]
pred_default = (test_prob >= 0.5).astype(int)
pred_tuned = (test_prob >= best_thr).astype(int)

def report(name, p):
    print(f"\n{name} (threshold={best_thr if name != 'default' else 0.5})")
    print(f"  recall={recall_score(y_test, p):.3f}  precision={precision_score(y_test, p):.3f}  "
          f"f1={f1_score(y_test, p):.3f}  roc_auc={roc_auc_score(y_test, test_prob):.3f}")
    print(f"  confusion matrix: {confusion_matrix(y_test, p).tolist()}")

mlflow.set_tracking_uri("sqlite:///C:/pdm-project/mlflow.db")
mlflow.set_experiment("pdm_failure_prediction")

with mlflow.start_run(run_name="grad_boosting_tuned"):
    mlflow.log_param("threshold", best_thr)
    mlflow.log_metrics({
        "recall": recall_score(y_test, pred_tuned),
        "precision": precision_score(y_test, pred_tuned),
        "f1": f1_score(y_test, pred_tuned),
        "roc_auc": roc_auc_score(y_test, test_prob),
    })

print("=" * 60)
print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
print(f"Failures in val: {y_val.sum()}, in test: {y_test.sum()}")
report("GB default", pred_default)
report("GB tuned   ", pred_tuned)
print("\nLogged to MLflow as run 'grad_boosting_tuned'")
