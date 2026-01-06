"""
Generate a text report for every cached user in src4/cache using the current
hybrid scoring logic (no API calls).
"""
from pathlib import Path

from cache_utils import load_cache
from config import Config
from feature_extractor import FeatureExtractor
from model_manager import ModelManager
from nlp_model import NLPModel
from profile_scoring import (
    combine_profile_scores,
    compute_profile_heuristic_score,
    display_name_bot_hint,
    username_bot_hint,
)


def compute_scores(profile_model, nlp_model, username):
    user_details, recent_tweets = load_cache(username)
    if not user_details:
        return None

    df_features = FeatureExtractor.process_data(user_details, recent_tweets)
    preds = profile_model.predict(df_features)
    profile_ml_prob = float(sum(preds) / len(preds)) if len(preds) > 0 else 0.5
    profile_heur_prob, heur_details = compute_profile_heuristic_score(user_details, recent_tweets)
    profile_bot_prob = combine_profile_scores(
        profile_ml_prob, profile_heur_prob, Config.PROFILE_HEURISTIC_WEIGHT
    )
    name_hint = username_bot_hint(user_details.username) + display_name_bot_hint(
        getattr(user_details, "name", "")
    )
    profile_bot_prob = min(1.0, profile_bot_prob + name_hint)

    text_bot_prob = nlp_model.predict_score(recent_tweets)
    text_bot_prob = min(1.0, text_bot_prob + name_hint)

    final_bot_prob = min(1.0, (profile_bot_prob * 0.70) + (text_bot_prob * 0.30) + name_hint * 0.5)
    trust_score = (1.0 - final_bot_prob) * 100

    if final_bot_prob >= Config.FLAGGED_BOT_THRESHOLD:
        decision = "⚠️  LIKELY BOT"
    elif final_bot_prob >= 0.48:
        decision = "🤔  BORDERLINE / SUSPICIOUS"
    else:
        decision = "✅  HUMAN / TRUSTWORTHY"

    return {
        "username": user_details.username,
        "profile_ml": profile_ml_prob,
        "profile_heur": profile_heur_prob,
        "profile_combined": profile_bot_prob,
        "text": text_bot_prob,
        "final": final_bot_prob,
        "trust": trust_score,
        "decision": decision,
        "tweet_count": len(recent_tweets or []),
        "duplicate_ratio": heur_details.get("duplicate_ratio", 0.0),
        "repetitive_ratio": heur_details.get("repetitive_ratio", 0.0),
    }


def main():
    cache_dir = Path(__file__).resolve().parent / "cache"
    report_path = Path(__file__).resolve().parent / "cache_reports.txt"

    usernames = [p.stem for p in cache_dir.glob("*.json")]
    usernames.sort()

    profile_model = ModelManager()
    profile_model.train_model(filter_noise=Config.PROFILE_TRAIN_FILTER_NOISE)
    nlp_model = NLPModel()
    nlp_model.train()

    lines = []
    for uname in usernames:
        res = compute_scores(profile_model, nlp_model, uname)
        if not res:
            lines.append(f"@{uname}: (cache load failed)")
            continue

        lines.append(f"@{res['username']}")
        lines.append(
            f"  Final Bot Prob: {res['final']*100:5.2f}% | Trust: {res['trust']:5.2f} | Decision: {res['decision']}"
        )
        lines.append(
            f"  Profile ML: {res['profile_ml']*100:5.2f}% | Heuristic: {res['profile_heur']*100:5.2f}% | Combined: {res['profile_combined']*100:5.2f}%"
        )
        lines.append(f"  Content (NLP): {res['text']*100:5.2f}% | Tweets: {res['tweet_count']}")
        lines.append(
            f"  duplicate_ratio={res['duplicate_ratio']:.2f} | repetitive_ratio={res['repetitive_ratio']:.2f}"
        )
        lines.append("-" * 60)

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to {report_path} ({len(usernames)} users).")


if __name__ == "__main__":
    main()
