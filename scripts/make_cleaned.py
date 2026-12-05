import os
import pandas as pd
import psycopg2
from sqlalchemy import create_engine, text

def get_conn():
    return psycopg2.connect(
        host="127.0.0.1", port=5433, dbname="pdm_project",
        user="postgres", password=os.environ["PGPASSWORD"],
    )

engine = create_engine(
    "postgresql+psycopg2://",
    creator=get_conn,
)

df = pd.read_sql("SELECT * FROM raw.ai4i2020", engine)
n0 = len(df)

# 1. Пропуски: строк с пропусками нет (EDA), но проверку оставляем на случай новых данных
n_na = df.isna().any(axis=1).sum()
df = df.dropna()

# 2. Дубликаты: по product_id
n_dup = df.duplicated(subset=["product_id"]).sum()
df = df.drop_duplicates(subset=["product_id"])

# 3. Валидация значений: физически невозможные значения -> удалить
valid = (
    df["air_temp_k"].between(290, 310)
    & df["process_temp_k"].between(300, 320)
    & df["rotational_speed_rpm"].between(1000, 3000)
    & df["torque_nm"].between(0, 100)
    & df["tool_wear_min"].between(0, 300)
    & df["type"].isin(["L", "M", "H"])
)
n_invalid = int((~valid).sum())
df = df[valid]

# 4. Категория type: привести к верхнему регистру (на случай грязных данных)
df["type"] = df["type"].str.upper()

# 5. Выбросы НЕ удаляем: значения физически корректны (решение зафиксировано в отчёте)

df.to_sql("ai4i2020", engine, schema="cleaned", if_exists="replace", index=False)

with engine.connect() as c:
    n_cleaned = c.execute(text("SELECT COUNT(*) FROM cleaned.ai4i2020")).scalar()

print(f"Source rows: {n0}")
print(f"Dropped NA: {n_na}, duplicates: {n_dup}, invalid: {n_invalid}")
print(f"Cleaned rows: {n_cleaned}")
