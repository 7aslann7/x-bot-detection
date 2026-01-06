from model_manager import ModelManager
from nlp_model import NLPModel
from twitter_client import TwitterClientPool
from feature_extractor import FeatureExtractor
from profile_scoring import (
    compute_profile_heuristic_score,
    combine_profile_scores,
    username_bot_hint,
    display_name_bot_hint,
)
from config import Config
from cache_utils import load_cache, save_cache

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
    profile_model.train_model(filter_noise=Config.PROFILE_TRAIN_FILTER_NOISE)

    print("\n--- [2/3] Loading NLP Model (Content Analysis) ---")
    nlp_model = NLPModel()
    nlp_model.train()

    # 2) Initialize Twitter API
    print("\n--- [3/3] Connecting to Twitter API ---")
    client_pool = TwitterClientPool()
    has_api_clients = client_pool.has_clients
    if not has_api_clients:
        print("WARNING: No API clients configured. Only Mock (Test) mode is available.")
    else:
        print(f"Loaded {client_pool.client_count} API client(s).")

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
            user_details, recent_tweets = client_pool.get_mock_data(real_username)

        else:
            # 1) Try cache first (works in mock/no-API mode too)
            cached_user, cached_tweets = load_cache(target_username)
            if cached_user:
                print(f"✅ Loaded from CACHE for '{target_username}' (No API call).")
                user_details, recent_tweets = cached_user, cached_tweets
            else:
                if not has_api_clients:
                    print("WARNING: No API clients and user not in cache. Cannot analyze this handle.")
                    continue

                session, wait_seconds = client_pool.acquire_client()
                if not session:
                    if wait_seconds is None:
                        print("WARNING: No API clients configured. Only Mock mode is available.")
                    else:
                        wait_minutes = max(1, int((wait_seconds + 59) // 60))
                        print(f"All API clients are in cooldown. Try again in ~{wait_minutes} min.")
                    continue

                print(f"Fetching data for '{target_username}' (API via {session.name})...")
                user_details = session.get_user_details(target_username)
                if user_details:
                    recent_tweets = session.get_recent_tweets(
                        user_details.id,
                        max_results=Config.TWEETS_PER_USER,
                    )

                    # Cache only if we actually got tweets (avoid caching incomplete snapshots)
                    if recent_tweets and len(recent_tweets) > 0:
                        save_cache(target_username, user_details, recent_tweets)
                        print(f"💾 Saved to CACHE: {target_username}")
                    else:
                        print("⚠️  Tweets unavailable (rate limit or no tweets). Cache not updated.")

        if not user_details:
            print("❌ User not found or private.")
            continue

        uname = str(user_details.username).lower()

        # --- STEP 1: PROFILE ANALYSIS ---
        df_features = FeatureExtractor.process_data(user_details, recent_tweets)
        preds = profile_model.predict(df_features)
        # preds bazen numpy array, bazen list gelebilir
        profile_ml_prob = float(sum(preds) / len(preds)) if len(preds) > 0 else 0.5
        profile_heur_prob, heur_details = compute_profile_heuristic_score(user_details, recent_tweets)
        profile_bot_prob = combine_profile_scores(
            profile_ml_prob,
            profile_heur_prob,
            Config.PROFILE_HEURISTIC_WEIGHT,
        )
        profile_bot_prob = min(
            1.0,
            profile_bot_prob
            + username_bot_hint(user_details.username)
            + display_name_bot_hint(getattr(user_details, "name", "")),
        )

        # --- STEP 2: CONTENT ANALYSIS (NLP) ---
        text_bot_prob = nlp_model.predict_score(recent_tweets)
        text_bot_prob = min(
            1.0,
            text_bot_prob
            + username_bot_hint(user_details.username)
            + display_name_bot_hint(getattr(user_details, "name", "")),
        )

        # --- STEP 3: HYBRID DECISION ---
        bot_name_hint_val = username_bot_hint(user_details.username) + display_name_bot_hint(
            getattr(user_details, "name", "")
        )
        final_bot_prob = (profile_bot_prob * 0.70) + (text_bot_prob * 0.30)
        final_bot_prob = min(1.0, final_bot_prob + bot_name_hint_val * 0.5)
        trust_score = (1.0 - final_bot_prob) * 100

        # Collect tweets for graph analysis (this run only)
        collected_tweets[uname] = [_tweet_to_text(t) for t in (recent_tweets or [])]

        # Flag bots for removal experiment
        if final_bot_prob >= Config.FLAGGED_BOT_THRESHOLD:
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

        print(f"   - ML Score: %{profile_ml_prob * 100:.1f}")
        print(f"   - Heuristic Score: %{profile_heur_prob * 100:.1f}")
        print(f"   -> Combined Suspicion Score: %{profile_bot_prob * 100:.1f}")
        if Config.SHOW_PROFILE_FACTORS:
            print(f"   - Tweet Rate/day: {heur_details['tweet_rate_per_day']:.1f}")
            print(f"   - Promo Ratio: {heur_details['promo_ratio']:.2f}")
            print(f"   - URL Ratio: {heur_details['url_ratio']:.2f}")
            print(f"   - Duplicate Ratio: {heur_details['duplicate_ratio']:.2f}")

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

        if final_bot_prob >= 0.54:
            print("\n   DECISION: ⚠️  LIKELY BOT")
        elif final_bot_prob >= 0.48:
            print("\n   DECISION: 🤔  BORDERLINE / SUSPICIOUS")
        else:
            print("\n   DECISION: ✅  HUMAN / TRUSTWORTHY")
        print("=" * 60)


if __name__ == "__main__":
    main()
