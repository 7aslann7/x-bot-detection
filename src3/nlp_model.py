import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline

class NLPModel:
    def __init__(self):
        self.project_root = Path(__file__).resolve().parents[1]
        self.module_root = Path(__file__).resolve().parent
        # Data paths
        self.bot_text_path = self.project_root / "data" / "new" / "all_50_bot_tweets.csv"
        self.human_text_path = self.project_root / "data" / "new" / "all_50_human_tweets.csv"
        
        # Save path
        self.model_save_path = self.module_root / "models" / "nlp_model.pkl"
        self.model = None
        
    def train(self, force_retrain=False):
        """Trains an NLP model to distinguish between Bot and Human language."""
        
        # 1. Check for saved model
        if not force_retrain and os.path.exists(self.model_save_path):
            print(f"💾 Saved NLP Model found: {self.model_save_path}")
            try:
                self.model = joblib.load(self.model_save_path)
                print("✅ NLP Model loaded successfully (Training Skipped).")
                return
            except Exception as e:
                print(f"⚠️ Failed to load NLP model, retraining. Error: {e}")
        
        print(f"Starting NLP Training...")
        
        try:
            # Read data
            df_bots = pd.read_csv(self.bot_text_path, usecols=["Tweet_text"]).dropna()
            df_humans = pd.read_csv(self.human_text_path, usecols=["Tweet_text"]).dropna()
            
            # Labeling
            df_bots["label"] = 1  # Bot
            df_humans["label"] = 0 # Human
            
            print(f"   - Bot Tweets: {len(df_bots)}")
            print(f"   - Human Tweets: {len(df_humans)}")
            
            # Merge and Shuffle
            df_train = pd.concat([df_bots, df_humans])
            df_train = df_train.sample(frac=1, random_state=42).reset_index(drop=True)
            
            print(f"NLP Dataset: {len(df_train)} tweets (FULL CAPACITY).")
            
            # --- NLP Pipeline (SVM) ---
            self.model = make_pipeline(
                TfidfVectorizer(stop_words="english", max_features=20000),
                SGDClassifier(loss='log_loss', random_state=42, class_weight='balanced', max_iter=1000)
            )
            
            self.model.fit(df_train["Tweet_text"].astype(str), df_train["label"])
            
            # --- SAVE ---
            os.makedirs(self.model_save_path.parent, exist_ok=True)
            joblib.dump(self.model, self.model_save_path)
            print(f"💾 NLP Model Saved: {self.model_save_path}")
            print("NLP Model Ready! 🧠")
            
            # --- VERIFICATION TEST ---
            print("\n   [NLP Verification Test]")
            test_sentences = [
                "CLICK HERE FREE IPHONE!!! http://spam.link",
                "Just having coffee with friends. Beautiful day."
            ]
            probs = self.model.predict_proba(test_sentences)[:, 1]
            print(f"   - '{test_sentences[0]}' -> Bot Score: %{probs[0]*100:.1f}")
            print(f"   - '{test_sentences[1]}' -> Bot Score: %{probs[1]*100:.1f}")
            print("   -------------------------")
            
        except Exception as e:
            print(f"NLP Training Error: {e}")

    def predict_score(self, tweets_list):
        """
        Returns the average BOT probability (0.0 - 1.0) for a list of tweets.
        """
        if self.model is None:
            self.train()
            
        if not tweets_list:
            return 0.5 
            
        texts = [t.text if hasattr(t, "text") else str(t) for t in tweets_list]
        
        # Predict
        probs = self.model.predict_proba(texts)
        avg_bot_prob = np.mean(probs[:, 1])
        
        return avg_bot_prob
