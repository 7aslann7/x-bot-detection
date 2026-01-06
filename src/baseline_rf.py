# src/baseline_rf.py
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# Find project root (one level above src) and set CSV path
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "bot_detection_data.csv"

print("🔹 Using data file:", DATA_PATH)

df = pd.read_csv(DATA_PATH)

print("🔹 Columns in dataset:")
print(df.columns)

# =============================
# 1) Fix column names
# =============================

COL_USER_ID      = "User ID"
COL_USERNAME     = "Username"
COL_TWEET        = "Tweet"
COL_RETWEET      = "Retweet Count"
COL_MENTION      = "Mention Count"
COL_VERIFIED     = "Verified"
COL_BOT_LABEL    = "Bot Label"
COL_HASHTAGS     = "Hashtags"   # NaN or string

# =============================
# 2) Feature calculation
# =============================

# Tweet length (character count)
df["tweet_length"] = df[COL_TWEET].astype(str).str.len()

# Hashtag count:
# - 0 if NaN
# - if string, split by space or comma
def count_hashtags(val):
    if pd.isna(val):
        return 0
    s = str(val).strip()
    if not s:
        return 0
    # try splitting by both space and comma
    # example: "both live" or "tag1, tag2"
    if "," in s:
        parts = [p for p in s.split(",") if p.strip()]
    else:
        parts = [p for p in s.split(" ") if p.strip()]
    return len(parts)

df["hashtag_count"] = df[COL_HASHTAGS].apply(count_hashtags)

# Verified -> 1/0
df["verified_flag"] = df[COL_VERIFIED].astype(bool).astype(int)

# Use retweet and mention counts directly
df["retweet_count"] = df[COL_RETWEET]
df["mention_count"] = df[COL_MENTION]

# =============================
# 3) Feature matrix + label
# =============================

feature_cols = [
    "retweet_count",
    "mention_count",
    "tweet_length",
    "hashtag_count",
    "verified_flag",
]

X = df[feature_cols].fillna(0.0)

# Label: Bot Label (assume 0/1)
y_raw = df[COL_BOT_LABEL]

# If string like "1"/"0", cast to int
if y_raw.dtype == "O":
    y = y_raw.astype(str).astype(int)
else:
    y = y_raw

print("\n🔹 Label distribution:")
print(y.value_counts())

# =============================
# 4) Train-test split
# =============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y if len(y.unique()) > 1 else None
)

# =============================
# 5) RandomForest model
# =============================

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",   # helps a bit with bot/human imbalance
)

model.fit(X_train, y_train)

# =============================
# 6) Evaluation
# =============================

y_pred = model.predict(X_test)

print("\n🔹 Classification report:")
print(classification_report(y_test, y_pred, digits=3))

print("\n🔹 Confusion matrix:")
print(confusion_matrix(y_test, y_pred))

# =============================
# 7) Feature importance plot
# =============================

importances = model.feature_importances_
sorted_idx = np.argsort(importances)[::-1]

plt.figure()
plt.bar(
    [feature_cols[i] for i in sorted_idx],
    [importances[i] for i in sorted_idx]
)
plt.title("Feature Importance (RandomForest)")
plt.ylabel("Importance")
plt.xlabel("Feature")
plt.tight_layout()
out_path = ROOT_DIR / "rf_feature_importance.png"
plt.savefig(out_path, dpi=150)
plt.close()

print(f"\n✅ Saved feature importance plot as {out_path}")
