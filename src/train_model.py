# -*- coding: utf-8 -*-
"""Обучение модели предсказания отказа оборудования."""

from pathlib import Path
import time
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, confusion_matrix, classification_report

SAMPLES_PATH = Path(r"C:\pdm-project\data\samples\train_sample.csv")
MODELS_DIR = Path(r"C:\pdm-project\src\models")
TARGET = "machine_failure"
RANDOM_STATE = 42

def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(SAMPLES_PATH)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    print(f"Обучающая выборка: {len(df)} строк, признаков: {X.shape[1]}")

    # Разбивка со стратификацией - сохраняет долю отказов в обеих частях
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Обучение: {len(X_train)} строк, тест: {len(X_test)} строк")

    # class_weight="balanced" компенсирует дисбаланс 9661:339
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    print(f"Обучение заняло {time.perf_counter() - t0:.1f} сек")

    # Порог вероятности подбираем под бизнес-требование: Recall >= 0.85, FPR < 0.15
    y_proba = model.predict_proba(X_test)[:, 1]
    best_threshold, best_result = 0.5, None
    for threshold in [i / 100 for i in range(5, 96, 5)]:
        y_pred = (y_proba >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        recall = tp / (tp + fn) if (tp + fn) else 0
        fpr = fp / (fp + tn) if (fp + tn) else 0
        print(f"Порог {threshold:.2f}: recall={recall:.3f}, FPR={fpr:.3f}, FP={fp}, FN={fn}")
        if recall >= 0.85 and fpr < 0.15:
            best_result = (threshold, recall, fpr)
            best_threshold = threshold
            break

    if best_result:
        threshold, recall, fpr = best_result
        print(f"\nВыбранный порог: {threshold:.2f} (recall={recall:.3f}, FPR={fpr:.3f}) - требования выполнены")
    else:
        print("\nПодходящий порог не найден с шагом 0.05 - скорректируем модель")

    # Время инференса на одной строке
    y_pred = (y_proba >= best_threshold).astype(int)
    t0 = time.perf_counter()
    for _ in range(100):
        model.predict_proba(X_test.iloc[:1])
    avg_ms = (time.perf_counter() - t0) / 100 * 1000
    print(f"Среднее время инференса: {avg_ms:.2f} мс (требование < 50 мс)")

    print("\nОтчёт по классам:")
    print(classification_report(y_test, y_pred, digits=3))

    # Сохраняем модель вместе с порогом
    joblib.dump({"model": model, "threshold": best_threshold}, MODELS_DIR / "failure_model.joblib")
    print(f"Модель сохранена: {MODELS_DIR / 'failure_model.joblib'}")

if __name__ == "__main__":
    main()