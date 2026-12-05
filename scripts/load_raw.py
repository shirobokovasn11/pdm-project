import os
import pandas as pd
import psycopg2

CSV_PATH = r"C:\pdm-project\data\raw\ai4i2020.csv"

df = pd.read_csv(CSV_PATH)
df.columns = [
    "udi", "product_id", "type",
    "air_temp_k", "process_temp_k", "rotational_speed_rpm",
    "torque_nm", "tool_wear_min",
    "machine_failure", "twf", "hdf", "pwf", "osf", "rnf",
]

conn = psycopg2.connect(
    host="127.0.0.1", port=5433, dbname="pdm_project",
    user="postgres", password=os.environ["PGPASSWORD"],
)
cur = conn.cursor()

cur.execute("CREATE SCHEMA IF NOT EXISTS raw")
cur.execute("DROP TABLE IF EXISTS raw.ai4i2020")
cur.execute("""
    CREATE TABLE raw.ai4i2020 (
        udi INTEGER PRIMARY KEY,
        product_id TEXT,
        type TEXT,
        air_temp_k REAL,
        process_temp_k REAL,
        rotational_speed_rpm INTEGER,
        torque_nm REAL,
        tool_wear_min INTEGER,
        machine_failure INTEGER,
        twf INTEGER, hdf INTEGER, pwf INTEGER, osf INTEGER, rnf INTEGER
    )
""")

rows = list(df.itertuples(index=False, name=None))
args_str = ",".join(
    cur.mogrify("(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)", r).decode()
    for r in rows
)
cur.execute("INSERT INTO raw.ai4i2020 VALUES " + args_str)
conn.commit()

cur.execute("SELECT COUNT(*) FROM raw.ai4i2020")
print("Rows loaded:", cur.fetchone()[0])

cur.close()
conn.close()
