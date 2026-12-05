# -*- coding: utf-8 -*-
"""ETL: сырые данные AI4I 2020 -> обучающая выборка."""

from pathlib import Path
import pandas as pd

RAW_PATH = Path(r"C:\pdm-project\data\raw\ai4i2020.csv")
PROCESSED_DIR = Path(r"C:\pdm-project\data\processed")
SAMPLES_DIR = Path(r"C:\pdm-project\data\samples")

TARGET = "Machine failure"
ID_COLS = ["UDI", "Product ID"]
LEAK_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]  # раскрывают причину отказа - в фичи не пойдём

def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_PATH)
    print(f"Загружено строк: {len(df)}")

    df = df.rename(columns={
        "Air temperature [K]": "air_temp_k",
        "Process temperature [K]": "process_temp_k",
        "Rotational speed [rpm]": "rotational_speed_rpm",
        "Torque [Nm]": "torque_nm",
        "Tool wear [min]": "tool_wear_min",
        "Machine failure": "machine_failure",
        "Type": "product_type",
    })

    assert df["UDI"].is_unique, "Дубликаты в UDI"
    assert df.isna().sum().sum() == 0, "Есть пропуски"
    print("Пропусков нет, идентификаторы уникальны")

    # Инженерные признаки
    df["temp_diff_k"] = df["process_temp_k"] - df["air_temp_k"]
    df["power_kw"] = df["torque_nm"] * df["rotational_speed_rpm"] * 2 * 3.141592653589793 / 60000

    # Сохраняем обработанные данные
    processed = df.drop(columns=ID_COLS)
    processed.to_csv(PROCESSED_DIR / "processed.csv", index=False)
    print(f"Сохранено: {PROCESSED_DIR / 'processed.csv'} ({len(processed)} строк)")

    # Обучающая выборка: убираем утечку целевой переменной
    features = processed.drop(columns=LEAK_COLS + ["machine_failure"])
    features["machine_failure"] = processed["machine_failure"]

    # Кодируем тип продукта в числовые признаки (L/H/M)
    features = pd.get_dummies(features, columns=["product_type"], prefix="type")

    features.to_csv(SAMPLES_DIR / "train_sample.csv", index=False)
    print(f"Сохранено: {SAMPLES_DIR / 'train_sample.csv'} ({len(features)} строк)")
    print(f"Признаков: {features.shape[1] - 1}")

if __name__ == "__main__":
    main()