from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = Path("data/student.csv")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("========== DATASET BASIC DETAILS ==========")
print("Rows and columns:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print("\n========== PASS / FAIL COUNT ==========")
print(df["passed"].value_counts())

print("\nPass / Fail percentage:")
print(df["passed"].value_counts(normalize=True) * 100)

pass_fail_counts = df["passed"].value_counts().sort_index()

plt.figure(figsize=(6, 4))
plt.bar(["Fail", "Pass"], pass_fail_counts.values)
plt.title("Pass vs Fail Count")
plt.xlabel("Result")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "pass_fail_count.png")
plt.close()

study_result = df.groupby("studytime")["passed"].mean()

plt.figure(figsize=(6, 4))
plt.plot(study_result.index, study_result.values, marker="o")
plt.title("Average Pass Rate by Study Time")
plt.xlabel("Study Time Category")
plt.ylabel("Average Pass Rate")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "studytime_pass_rate.png")
plt.close()

numeric_df = df.select_dtypes(include="number")
correlation_with_passed = numeric_df.corr()["passed"].sort_values(ascending=False)

print("\n========== CORRELATION WITH PASSED ==========")
print(correlation_with_passed)

print("\nEDA completed successfully.")
print("Charts saved inside the outputs folder.")