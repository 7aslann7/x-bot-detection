import pandas as pd
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "bot_detection_data.csv"

df = pd.read_csv(DATA_PATH)

print("First 5 rows:")
print(df.head())

print("\nColumns:")
print(df.columns)
