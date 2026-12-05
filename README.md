# Прогнозирование отказа станка (PDM)

Дипломный проект: ML-сервис предсказания отказа оборудования на датасете AI4I 2020 Predictive Maintenance.

## Состав проекта

- `data/` — исходный датасет
- `scripts/` — пайплайн: подготовка данных, фичи, обучение, MLflow-эксперименты
- `src/api.py` — FastAPI-сервис предсказаний
- `models/final_model.joblib` — финальная модель + порог классификации
- `mlflow.db` — база экспериментов MLflow

## Модель

GradientBoostingClassifier, порог классификации 0,04 (подобран на валидации при условии recall >= 0,90).

Метрики на отложенном тесте (2000 строк, 68 отказов):

- recall: 0,956
- precision: 0,411
- f1: 0,575
- roc_auc: 0,99

Baseline (LogisticRegression, class_weight=balanced): recall 0,868, precision 0,176.

## Признаки

air_temp_k, process_temp_k, rotational_speed_rpm, torque_nm, tool_wear_min,
temp_diff_k, power_kw, type_code (L=0, M=1, H=2).

Признаки temp_diff_k и power_kw — инженерные (разница температур и механическая мощность).

## Запуск сервиса локально

    .venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000

## Запуск в Docker

    docker build -t pdm-api .
    docker run -p 8000:8000 pdm-api

## Проверка

    GET  http://127.0.0.1:8000/health
    POST http://127.0.0.1:8000/predict

Пример запроса:

    {
      "air_temp_k": 298.1,
      "process_temp_k": 308.6,
      "rotational_speed_rpm": 1551,
      "torque_nm": 42.8,
      "tool_wear_min": 0,
      "type": "M"
    }

Ответ содержит failure_probability (вероятность отказа) и failure_predicted (флаг срабатывания порога).
