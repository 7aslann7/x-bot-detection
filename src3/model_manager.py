import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

from text_features import extract_text_features

class ModelManager:
    def __init__(self, data_path=None):
        self.project_root = Path(__file__).resolve().parents[1]
        self.module_root = Path(__file__).resolve().parent
        
        if data_path is None:
            self.data_path = self.project_root / "data" / "bot_detection_data.csv"
        else:
            self.data_path = Path(data_path)
            
        # Model save path
        self.model_save_path = self.module_root / "models" / "profile_model.pkl"
        self.model = None
        
        self.feature_cols = [
            "retweet_count",
            "mention_count",
            "tweet_length",
            "hashtag_count",
            "verified_flag",
            "followers_count",
            "account_age_years",
            "url_count",
            "word_count",
            "exclamation_count",
            "question_count",
            "digit_ratio",
            "upper_ratio",
            "url_ratio",
        ]

    def train_model(self, force_retrain=False, filter_noise=False):
        """
        Trains the model or loads it from disk.
        force_retrain=True forces a new training session.
        """
        # 1. Check for saved model
        if not force_retrain and os.path.exists(self.model_save_path):
            print(f"💾 Saved Profile Model found: {self.model_save_path}")
            try:
                self.model = joblib.load(self.model_save_path)
                expected_features = len(self.feature_cols)
                model_features = getattr(self.model, "n_features_in_", None)
                if model_features is not None and model_features != expected_features:
                    print(
                        "⚠️ Model feature mismatch detected; retraining with updated features."
                    )
                    self.model = None
                else:
                    print("✅ Model loaded successfully (Training Skipped).")
                    return self.model
            except Exception as e:
                print(f"⚠️ Failed to load model, retraining. Error: {e}")

        # 2. Train New Model
        print(f"Loading training data: {self.data_path}")
        try:
            df = pd.read_csv(self.data_path)
        except FileNotFoundError:
            print("ERROR: Data file not found!")
            return None

        # --- CLEANUP ---
        df.columns = [c.strip() for c in df.columns]
        
        # --- PREPROCESSING ---
        if "Tweet" not in df.columns:
            df["Tweet"] = ""

        if "Verified" in df.columns:
            df["verified_flag"] = df["Verified"].astype(str).str.lower().map({'true': 1, 'false': 0, '1': 1, '0': 0}).fillna(0).astype(int)
        else:
            df["verified_flag"] = 0

        if "Follower Count" in df.columns:
            df["followers_count"] = pd.to_numeric(df["Follower Count"], errors='coerce').fillna(0)
        else:
            df["followers_count"] = 0

        if "Tweet" in df.columns:
            df["tweet_length"] = df["Tweet"].astype(str).str.len()
        else:
            df["tweet_length"] = 0

        def count_hashtags(val):
            if pd.isna(val): return 0
            s = str(val).strip()
            if not s: return 0
            return len(s.split(" "))
        
        if "Hashtags" in df.columns:
            df["hashtag_count"] = df["Hashtags"].apply(count_hashtags)
        else:
            df["hashtag_count"] = 0

        df["mention_count"] = pd.to_numeric(df["Mention Count"], errors='coerce').fillna(0) if "Mention Count" in df.columns else 0
        df["retweet_count"] = pd.to_numeric(df["Retweet Count"], errors='coerce').fillna(0) if "Retweet Count" in df.columns else 0

        text_series = df["Tweet"].fillna("").astype(str)
        text_features = text_series.apply(extract_text_features)
        text_df = pd.DataFrame(list(text_features))
        df = pd.concat([df, text_df], axis=1)
        
        date_col = "Created At"
        if date_col in df.columns:
            now = pd.Timestamp.now()
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
            df["account_age_years"] = (now - df[date_col]).dt.days / 365.0
            df["account_age_years"] = df["account_age_years"].fillna(0)
        else:
            df["account_age_years"] = 0
        
        label_col = "Bot Label"
        if label_col not in df.columns:
            print("ERROR: 'Bot Label' column missing!")
            return None
            
        y = pd.to_numeric(df[label_col], errors='coerce').fillna(0).astype(int)
        df["target"] = y

        print(f"Raw Data Size: {len(df)}")

        df_clean = df.copy()
        if filter_noise:
            # Optional heuristic cleanup, can remove strong outliers
            condition_1 = ~((df["target"] == 1) & (df["followers_count"] > 1000))
            condition_2 = ~((df["target"] == 0) & (df["followers_count"] < 200))
            df_clean = df[condition_1 & condition_2].copy()
            print(f"Cleaned Data Size: {len(df_clean)}")

        y = df_clean["target"]
        X = df_clean[self.feature_cols].fillna(0)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )
        
        print(f"Training Profile Model... (Size: {len(X)} rows)")
        self.model = RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
            min_samples_leaf=2,
            n_jobs=-1,
        )
        
        self.model.fit(X_train, y_train)
        
        # --- SAVE ---
        os.makedirs(self.model_save_path.parent, exist_ok=True)
        joblib.dump(self.model, self.model_save_path)
        print(f"💾 Profile Model Saved: {self.model_save_path}")
        
        # Report
        y_pred = self.model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print("-" * 40)
        print(f"🏆 MODEL TRAINING RESULT 🏆")
        print(f"Test Accuracy: %{acc * 100:.2f}")
        print("-" * 40)
        
        return self.model

    def predict(self, X_new):
        if self.model is None:
            self.train_model()
            
        if X_new.empty:
            return []

        for col in self.feature_cols:
            if col not in X_new.columns:
                X_new[col] = 0

        X_subset = X_new[self.feature_cols].fillna(0)
        return self.model.predict_proba(X_subset)[:, 1]
