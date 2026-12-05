import os
import pandas as pd
import psycopg2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

conn = psycopg2.connect(
    host="127.0.0.1", port=5433, dbname="pdm_project",
    user="postgres", password=os.environ["PGPASSWORD"],
)
df = pd.read_sql("SELECT * FROM raw.ai4i2020", conn)
conn.close()

print("=" * 60)
print("1. STRUCTURE")
print("=" * 60)
print(f"Rows: {len(df)}, Columns: {len(df.columns)}")
print(df.dtypes)
print("\nHead:")
print(df.head())
print("\nMissing values per column:")
print(df.isna().sum())
print("\nDuplicates:", df.duplicated().sum())

num_cols = ["air_temp_k", "process_temp_k", "rotational_speed_rpm",
            "torque_nm", "tool_wear_min"]
print("\n" + "=" * 60)
print("2. NUMERIC STATS")
print("=" * 60)
print(df[num_cols].describe().round(2))

print("\n" + "=" * 60)
print("3. CATEGORICAL")
print("=" * 60)
print(df["type"].value_counts())

print("\n" + "=" * 60)
print("4. TARGET BALANCE")
print("=" * 60)
print(df["machine_failure"].value_counts())
print("\nFailure rate: %.2f%%" % (df["machine_failure"].mean() * 100))
for col in ["twf", "hdf", "pwf", "osf", "rnf"]:
    print(f"{col}: {df[col].sum()}")

print("\n" + "=" * 60)
print("5. CORRELATIONS")
print("=" * 60)
corr = df[num_cols + ["machine_failure"]].corr()
print(corr.round(3))

print("\n" + "=" * 60)
print("6. OUTLIERS (IQR)")
print("=" * 60)
for col in num_cols:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = ((df[col] < lo) | (df[col] > hi)).sum()
    print(f"{col}: {n_out} outliers ({n_out / len(df) * 100:.1f}%)")

# Формально: есть ли строки, где failure=1, но ни один флаг не поднят
mask = (df["machine_failure"] == 1) & (
    df[["twf", "hdf", "pwf", "osf", "rnf"]].sum(axis=1) == 0)
print(f"\nFailures without any failure type flag: {mask.sum()}")

os.makedirs(r"C:\pdm-project\reports", exist_ok=True)
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col in zip(axes.flat, num_cols):
    df[col].hist(bins=50, ax=ax)
    ax.set_title(col)
axes.flat[5].pie(df["machine_failure"].value_counts(),
                 labels=["OK", "Failure"], autopct="%1.1f%%")
plt.tight_layout()
plt.savefig(r"C:\pdm-project\reports\eda_overview.png", dpi=150)
print("\nSaved: reports/eda_overview.png")
