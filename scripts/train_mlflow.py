import os
import json
import pandas as pd
import psycopg2
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (recall_score, precision_score, f1_score,
                             roc_auc_score, confusion_matrix)
import mlflow
import mlflow.sklearn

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
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

mlflow.set_tracking_uri("sqlite:///C:/pdm-project/mlflow.db")
mlflow.set_experiment("pdm_failure_prediction")

candidates = {
    "logreg_balanced": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000,
                                   random_state=42)),
    ]),
    "random_forest": Pipeline([
        ("clf", RandomForestClassifier(
            n_estimators=300, class_weight="balanced",
            random_state=42, n_jobs=-1)),
    ]),
    "grad_boosting": Pipeline([
        ("clf", GradientBoostingClassifier(random_state=42)),
    ]),
}

results = {}
for name, model in candidates.items():
    with mlflow.start_run(run_name=name):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        metrics = {
            "recall": recall_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_prob),
        }
        mlflow.log_metrics(metrics)
        mlflow.log_param("n_train", len(X_train))
        mlflow.log_param("n_test", len(X_test))
        mlflow.sklearn.log_model(model, name="model",
                                 skops_trusted_types=["sklearn.tree._tree.Tree"])
        results[name] = metrics
        results[name]["cm"] = confusion_matrix(y_test, y_pred).tolist()

print("=" * 70)
for name, m in results.items():
    print(f"\n{name}")
    print(f"  recall={m['recall']:.3f}  precision={m['precision']:.3f}  "
          f"f1={m['f1']:.3f}  roc_auc={m['roc_auc']:.3f}")
    print(f"  confusion matrix: {m['cm']}")

best = max(results, key=lambda n: results[n]["recall"])
print("\n" + "=" * 70)
print(f"BEST BY RECALL: {best}  recall={results[best]['recall']:.3f}")
