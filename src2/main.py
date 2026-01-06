import os
import json
from types import SimpleNamespace
from datetime import datetime

from model_manager import ModelManager
from nlp_model import NLPModel
from twitter_client import TwitterClient
from feature_extractor import FeatureExtractor
from config import Config

# Graph utilities (your src2/graph_analysis.py)
from graph_analysis import build_mention_graph, basic_metrics, remove_flagged_bots


# -------------------------
# Helpers
# -------------------------
def _tweet_to_text(t):
    if t is None:
        return ""
    if hasattr(t, "text") and t.text:
        return t.text
    if isinstance(t, dict):
        return str(t.get("text", ""))
    return str(t)


# -------------------------
# Disk Cache (avoid re-calling API)
# -------------------------
CACHE_DIR = os.path.join(os.getcwd(), "cache")


def _cache_path(username: str) -> str:
    safe = username.lower().strip().replace("/", "_")
    return os.path.join(CACHE_DIR, f"{safe}.json")


def save_cache(username, user_details, recent_tweets):
    os.makedirs(CACHE_DIR, exist_ok=True)

    user_dict = {
        "id": getattr(user_details, "id", None),
        "username": getattr(user_details, "username", username),
        "created_at": str(getattr(user_details, "created_at", "")),
        "verified": getattr(user_details, "verified", False),
        "public_metrics": getattr(user_details, "public_metrics", {}),
    }

    tweets_list = []
    for t in (recent_tweets or []):
        tweets_list.append({
            "text": _tweet_to_text(t),
            "public_metrics": getattr(t, "public_metrics", {}),
            "entities": getattr(t, "entities", None),
            "lang": getattr(t, "lang", None),
        })

    payload = {
        "saved_at": datetime.utcnow().isoformat(),
        "user": user_dict,
        "tweets": tweets_list
    }

    with open(_cache_path(username), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_cache(username):
    path = _cache_path(username)
    if not os.path.exists(path):
        return None, None

    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    u = payload.get("user", {})
    tlist = payload.get("tweets", [])

    user_details = SimpleNamespace(
        id=u.get("id"),
        username=u.get("username", username),
        created_at=u.get("created_at"),
        verified=u.get("verified", False),
        public_metrics=u.get("public_metrics", {}),
    )

    recent_tweets = []
    for td in tlist:
        recent_tweets.append(SimpleNamespace(
            text=td.get("text", ""),
            public_metrics=td.get("public_metrics", {}),
            entities=td.get("entities", None),
            lang=td.get("lang", None),
        ))

    return user_details, recent_tweets


# -------------------------
# Main
# -------------------------
def main():
    print("--- X Bot Detection (HYBRID SYSTEM) Initializing ---")

    # For lightweight graph impact summary (in-memory for this run)
    collected_tweets = {}   # username -> [tweet_text...]
    flagged_bots = set()    # usernames flagged as bots (hybrid >= 0.60)

    # 1) Initialize Models
    print("\n--- [1/3] Loading Profile Model (Numerical Analysis) ---")
    profile_model = ModelManager()
    profile_model.train_model()

    print("\n--- [2/3] Loading NLP Model (Content Analysis) ---")
    nlp_model = NLPModel()
    nlp_model.train()

    # 2) Initialize Twitter API
    print("\n--- [3/3] Connecting to Twitter API ---")
    if not Config.BEARER_TOKEN:
        print("WARNING: Token missing in .env. Only Mock (Test) mode is available.")

    client = TwitterClient()

    # 3) Analysis Loop
    while True:
        target_username = input(
            "\nEnter username to analyze (e.g., 'elonmusk', 'test:bot', 'q' to quit): "
        ).strip()

        # Exit
        if target_username.lower() in ["q", "exit", "quit"]:
            print("Exiting...")

            # Graph summary (before/after)
            if collected_tweets:
                G = build_mention_graph(collected_tweets)
                before = basic_metrics(G)

                H = remove_flagged_bots(G, flagged_bots)
                after = basic_metrics(H)

                print("\n=== LIGHTWEIGHT GRAPH IMPACT SUMMARY (Mention Graph) ===")
                print(f"Accounts analyzed (this run): {len(collected_tweets)}")
                print(f"Bots flagged (hybrid >= 0.60): {len(flagged_bots)}")
                print("Before bot removal:", before)
                print("After bot removal :", after)
                print("========================================================\n")
            else:
                print("\n(No graph summary: no accounts analyzed in this run.)\n")

            break

        if not target_username:
            continue

        # --- Fetch Data ---
        user_details = None
        recent_tweets = []

        if target_username.startswith("test:"):
            real_username = target_username.split(":")[1]
            print(f"⚠️  MOCK MODE: Simulating data for '{real_username}'...")
            user_details, recent_tweets = client.get_mock_data(real_username)

        else:
            # 1) Try cache first
            cached_user, cached_tweets = load_cache(target_username)
            if cached_user:
                print(f"✅ Loaded from CACHE for '{target_username}' (No API call).")
                user_details, recent_tweets = cached_user, cached_tweets
            else:
                print(f"Fetching data for '{target_username}' (API)...")
                user_details = client.get_user_details(target_username)
                if user_details:
                    recent_tweets = client.get_recent_tweets(user_details.id, max_results=10)

                    # Cache only if we actually got tweets (avoid caching incomplete snapshots)
                    if recent_tweets and len(recent_tweets) > 0:
                        save_cache(target_username, user_details, recent_tweets)
                        print(f"💾 Saved to CACHE: {target_username}")
                    else:
                        print("⚠️  Tweets unavailable (rate limit or no tweets). Cache not updated.")

        if not user_details:
            print("❌ User not found or private.")
            continue

        # --- STEP 1: PROFILE ANALYSIS ---
        df_features = FeatureExtractor.process_data(user_details, recent_tweets)
        preds = profile_model.predict(df_features)
        # preds bazen numpy array, bazen list gelebilir
        profile_bot_prob = float(sum(preds) / len(preds)) if len(preds) > 0 else 0.0

        # --- STEP 2: CONTENT ANALYSIS (NLP) ---
        text_bot_prob = nlp_model.predict_score(recent_tweets)

        # --- STEP 3: HYBRID DECISION ---
        final_bot_prob = (profile_bot_prob * 0.60) + (text_bot_prob * 0.40)
        trust_score = (1.0 - final_bot_prob) * 100

        # Collect tweets for graph analysis (this run only)
        uname = str(user_details.username).lower()
        collected_tweets[uname] = [_tweet_to_text(t) for t in (recent_tweets or [])]

        # Flag bots for removal experiment
        if final_bot_prob >= 0.60:
            flagged_bots.add(uname)

        # --- REPORT ---
        print("\n" + "=" * 60)
        print(f" 🔎 HYBRID ANALYSIS REPORT: @{user_details.username}")
        print("=" * 60)

        print("📊 PROFILE ANALYSIS (Weight: 60%)")
        followers_val = df_features["followers_count"].iloc[0] if "followers_count" in df_features.columns else None
        age_val = df_features["account_age_years"].iloc[0] if "account_age_years" in df_features.columns else None

        if followers_val is not None:
            print(f"   - Followers: {float(followers_val):,.0f}")
        else:
            # fallback: try user_details public_metrics
            pm = getattr(user_details, "public_metrics", {}) or {}
            if "followers_count" in pm:
                print(f"   - Followers: {pm['followers_count']:,.0f}")
            else:
                print("   - Followers: (unavailable)")

        if age_val is not None:
            print(f"   - Account Age: {float(age_val):.1f} Years")
        else:
            print("   - Account Age: (unavailable)")

        print(f"   -> Suspicion Score: %{profile_bot_prob * 100:.1f}")

        print("\n📝 CONTENT ANALYSIS (Weight: 40%)")
        print(f"   - Tweets Analyzed: {len(recent_tweets)}")
        if recent_tweets:
            sample = _tweet_to_text(recent_tweets[0])
            print(f"   - Sample: \"{sample[:60]}...\"")
        else:
            print("   - Sample: (No tweets found)")

        print(f"   -> Suspicion Score: %{text_bot_prob * 100:.1f}")
        if text_bot_prob > 0.50:
            print("      (Language resembles spam/bot patterns!)")
        else:
            print("      (Language resembles natural human patterns.)")

        print("-" * 60)
        print("🎯 FINAL VERDICT")
        print(f"   BOT PROBABILITY: %{final_bot_prob * 100:.2f}")
        print(f"   TRUST SCORE: {trust_score:.2f} / 100")

        if final_bot_prob > 0.50:
            print("\n   DECISION: ⚠️  SUSPICIOUS / LIKELY BOT")
        else:
            print("\n   DECISION: ✅  HUMAN / TRUSTWORTHY")
        print("=" * 60)


if __name__ == "__main__":
    main()