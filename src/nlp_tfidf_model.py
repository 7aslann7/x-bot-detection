import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

# Path
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "bot_detection_data.csv"

print("🔹 Using:", DATA_PATH)

df = pd.read_csv(DATA_PATH)

# Tweet text
TEXT_COL = "Tweet"
LABEL_COL = "Bot Label"

X_text = df[TEXT_COL].astype(str)
y_raw = df[LABEL_COL]

# Take label as integer
y = y_raw.astype(int)

# TF-IDF Vectorizer
tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1,2),
    stop_words="english"
)

X = tfidf.fit_transform(X_text)

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Logistic Regression (works quite well)
model = LogisticRegression(max_iter=500)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n🔹 Classification Report (TF-IDF + LR):")
print(classification_report(y_test, y_pred, digits=3))

print("\n🔹 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
