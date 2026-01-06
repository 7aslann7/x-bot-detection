import json
import os
from types import SimpleNamespace
from datetime import datetime, timezone

CACHE_DIR = os.path.join(os.getcwd(), "cache")


def _cache_path(username: str) -> str:
    safe = username.lower().strip().replace("/", "_")
    return os.path.join(CACHE_DIR, f"{safe}.json")


def cache_exists(username: str) -> bool:
    return os.path.exists(_cache_path(username))


def _tweet_to_text(tweet):
    if tweet is None:
        return ""
    if hasattr(tweet, "text") and tweet.text:
        return tweet.text
    if isinstance(tweet, dict):
        return str(tweet.get("text", ""))
    return str(tweet)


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
    for tweet in (recent_tweets or []):
        tweets_list.append({
            "text": _tweet_to_text(tweet),
            "public_metrics": getattr(tweet, "public_metrics", {}),
            "entities": getattr(tweet, "entities", None),
            "lang": getattr(tweet, "lang", None),
        })

    payload = {
        "saved_at": datetime.now(timezone.utc).isoformat(),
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

    user = payload.get("user", {})
    tweets_list = payload.get("tweets", [])

    user_details = SimpleNamespace(
        id=user.get("id"),
        username=user.get("username", username),
        created_at=user.get("created_at"),
        verified=user.get("verified", False),
        public_metrics=user.get("public_metrics", {}),
    )

    recent_tweets = []
    for tweet_data in tweets_list:
        recent_tweets.append(SimpleNamespace(
            text=tweet_data.get("text", ""),
            public_metrics=tweet_data.get("public_metrics", {}),
            entities=tweet_data.get("entities", None),
            lang=tweet_data.get("lang", None),
        ))

    return user_details, recent_tweets
