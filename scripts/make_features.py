import os
import pandas as pd
import psycopg2
from sqlalchemy import create_engine, text

def get_conn():
    return psycopg2.connect(
        host="127.0.0.1", port=5433, dbname="pdm_project",
        user="postgres", password=os.environ["PGPASSWORD"],
    )

engine = create_engine("postgresql+psycopg2://", creator=get_conn)

df = pd.read_sql("SELECT * FROM cleaned.ai4i2020", engine)

# Признак 1: разница температур (борьба с мультиколлинеарностью air/process temp)
df["temp_diff_k"] = df["process_temp_k"] - df["air_temp_k"]

# Признак 2: механическая мощность P = torque * omega, omega = 2*pi*rpm/60
df["power_kw"] = df["torque_nm"] * df["rotational_speed_rpm"] * 2 * 3.14159265 / 60 / 1000

# Категорию type кодируем для ML: L=0, M=1, H=2 (порядок качества оборудования)
df["type_code"] = df["type"].map({"L": 0, "M": 1, "H": 2})

df.to_sql("ai4i2020", engine, schema="features", if_exists="replace", index=False)

with engine.connect() as c:
    n = c.execute(text("SELECT COUNT(*) FROM features.ai4i2020")).scalar()

print(f"Features rows: {n}")
print("New columns:", [col for col in df.columns if col.startswith(("temp_diff", "power", "type_code"))])
print(df[["temp_diff_k", "power_kw", "type_code"]].describe().round(2))
