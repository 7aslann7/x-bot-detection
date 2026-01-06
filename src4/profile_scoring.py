import re
from datetime import datetime, timezone

from text_features import extract_text_features
from pathlib import Path

PROMO_RE = re.compile(
    r"(utm_|ref=|affiliate|sponsor|sponsored|isbirligi|indirim|kampanya|kupon|firsat|stok|fiyat|"
    r"hediye|bedava|kargo|satinal|kampanya)",
    re.IGNORECASE,
)
PROMO_PHRASE_RE = re.compile(r"\\bsatin\\s+al\\b", re.IGNORECASE)
PRICE_RE = re.compile(r"(\\b\\d+[\\.,]?\\d*\\s?(?:tl|try|usd|eur|gbp)\\b|\\u20ba)", re.IGNORECASE)
DISCOUNT_RE = re.compile(r"(\\b\\d+%|%\\s*\\d+)", re.IGNORECASE)

TURKISH_MAP = {
    0x0131: "i",  # dotless i
    0x0130: "i",  # dotted I
    0x015F: "s",
    0x015E: "s",
    0x011F: "g",
    0x011E: "g",
    0x00E7: "c",
    0x00C7: "c",
    0x00F6: "o",
    0x00D6: "o",
    0x00FC: "u",
    0x00DC: "u",
}


def _normalize_text(text):
    return (text or "").translate(TURKISH_MAP).lower()


def _to_naive_datetime(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            return value.astimezone(timezone.utc).replace(tzinfo=None)
        return value
    if isinstance(value, str):
        try:
            cleaned = value.replace("Z", "+00:00")
            parsed = datetime.fromisoformat(cleaned)
            if parsed.tzinfo is not None:
                return parsed.astimezone(timezone.utc).replace(tzinfo=None)
            return parsed
        except ValueError:
            return None
    return None


def _account_age_years(created_at):
    dt = _to_naive_datetime(created_at)
    if dt is None:
        return 0.0
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    return max(0.0, (now - dt).days / 365.0)


def _safe_div(num, den):
    return num / den if den else 0.0


def compute_profile_heuristic_score(user_details, recent_tweets):
    metrics = getattr(user_details, "public_metrics", {}) or {}

    followers_count = int(metrics.get("followers_count") or 0)
    following_count = int(metrics.get("following_count") or 0)
    tweet_count = int(metrics.get("tweet_count") or 0)
    media_count = int(metrics.get("media_count") or 0)

    verified = bool(getattr(user_details, "verified", False))
    account_age_years = _account_age_years(getattr(user_details, "created_at", None))
    account_age_days = max(account_age_years * 365.0, 1.0)

    tweet_rate = _safe_div(tweet_count, account_age_days)
    follow_ratio = _safe_div(following_count, max(followers_count, 1))
    media_ratio = _safe_div(media_count, max(tweet_count, 1))

    url_count = 0
    word_count = 0
    hashtag_count = 0
    promo_hits = 0
    price_hits = 0
    link_only_hits = 0
    low_engagement_hits = 0
    repetitive_hits = 0
    repetitive_token_hits = 0
    norm_texts = []
    tweet_total = 0

    for tweet in (recent_tweets or []):
        tweet_total += 1
        text = tweet.text if hasattr(tweet, "text") else str(tweet)
        feats = extract_text_features(text)
        url_count += feats["url_count"]
        word_count += feats["word_count"]

        normalized = _normalize_text(text)
        if PROMO_RE.search(normalized) or PROMO_PHRASE_RE.search(normalized):
            promo_hits += 1
        if PRICE_RE.search(text) or DISCOUNT_RE.search(text):
            price_hits += 1
        if feats["url_count"] > 0 and feats["word_count"] <= 4:
            link_only_hits += 1

        # Repetition heuristics: very low unique word ratio or repeated bark-like tokens
        # Normalized text for duplicate detection
        clean_text = re.sub(r"https?://\\S+", "", text.lower())
        clean_text = re.sub(r"\\s+", " ", clean_text).strip()
        norm_texts.append(clean_text)

        words = [w.lower() for w in re.findall(r"[A-Za-z]+", text)]
        unique_words = set(words)
        unique_ratio = _safe_div(len(unique_words), max(len(words), 1))
        if unique_ratio < 0.35:
            repetitive_hits += 1
        bark_tokens = sum(1 for w in words if w in {"bark", "ruff", "woof"})
        if bark_tokens >= 3:
            repetitive_token_hits += 1

        entities = getattr(tweet, "entities", None) or {}
        hashtag_count += len(entities.get("hashtags", []))

        t_metrics = getattr(tweet, "public_metrics", None) or {}
        engagement = (
            int(t_metrics.get("like_count") or 0)
            + int(t_metrics.get("retweet_count") or 0)
            + int(t_metrics.get("reply_count") or 0)
            + int(t_metrics.get("quote_count") or 0)
        )
        if engagement <= 1:
            low_engagement_hits += 1

    url_ratio = _safe_div(url_count, max(word_count, 1))
    hashtags_per_tweet = _safe_div(hashtag_count, max(tweet_total, 1))
    promo_ratio = _safe_div(promo_hits, max(tweet_total, 1))
    price_ratio = _safe_div(price_hits, max(tweet_total, 1))
    link_only_ratio = _safe_div(link_only_hits, max(tweet_total, 1))
    low_engagement_ratio = _safe_div(low_engagement_hits, max(tweet_total, 1))
    repetitive_ratio = _safe_div(repetitive_hits, max(tweet_total, 1))
    repetitive_token_ratio = _safe_div(repetitive_token_hits, max(tweet_total, 1))
    # Duplicate tweets ratio
    if norm_texts:
        counts = {}
        for t in norm_texts:
            counts[t] = counts.get(t, 0) + 1
        dup_total = sum(c for c in counts.values() if c > 1)
        duplicate_ratio = _safe_div(dup_total, max(tweet_total, 1))
    else:
        duplicate_ratio = 0.0

    score = 0.0

    # New account signals
    if account_age_years < 0.25:
        score += 0.20
    elif account_age_years < 1.0:
        score += 0.10

    # High posting rate
    if tweet_rate > 50:
        score += 0.25
    elif tweet_rate > 20:
        score += 0.15
    elif tweet_rate > 10:
        score += 0.08

    # Following / follower imbalance
    if follow_ratio > 2:
        score += 0.15
    elif follow_ratio > 1:
        score += 0.10
    elif follow_ratio > 0.5:
        score += 0.05

    # Low follower count
    if followers_count < 50:
        score += 0.20
    elif followers_count < 200:
        score += 0.10

    # URL-heavy behavior
    if url_ratio > 0.30:
        score += 0.15
    elif url_ratio > 0.20:
        score += 0.10
    elif url_ratio > 0.10:
        score += 0.05

    # Promo/discount-heavy behavior
    if promo_ratio > 0.60:
        score += 0.20
    elif promo_ratio > 0.30:
        score += 0.10

    if price_ratio > 0.50:
        score += 0.10
    elif price_ratio > 0.20:
        score += 0.05

    if link_only_ratio > 0.50:
        score += 0.10
    elif link_only_ratio > 0.20:
        score += 0.05

    # Heavy hashtag usage
    if hashtags_per_tweet > 5:
        score += 0.10
    elif hashtags_per_tweet > 2:
        score += 0.05

    # Media-heavy + high posting
    if media_ratio > 0.70 and tweet_rate > 20:
        score += 0.05

    # Consistently low engagement can be a weak bot signal
    if low_engagement_ratio > 0.70 and tweet_rate > 10:
        score += 0.05

    # Repetition / low diversity signals (e.g., bark/woof bots)
    if repetitive_ratio > 0.50:
        score += 0.35
    elif repetitive_ratio > 0.30:
        score += 0.20

    if repetitive_token_ratio > 0.20:
        score += 0.25

    if duplicate_ratio > 0.40:
        score += 0.50
    elif duplicate_ratio > 0.20:
        score += 0.35

    # Reduce risk for trusted-looking profiles
    if verified:
        score -= 0.20
    if followers_count > 1_000_000:
        score -= 0.20
    elif followers_count > 100_000:
        score -= 0.15
    elif followers_count > 10_000:
        score -= 0.10

    score = max(0.0, min(1.0, score))

    details = {
        "account_age_years": account_age_years,
        "tweet_rate_per_day": tweet_rate,
        "follow_ratio": follow_ratio,
        "url_ratio": url_ratio,
        "hashtags_per_tweet": hashtags_per_tweet,
        "promo_ratio": promo_ratio,
        "price_ratio": price_ratio,
        "link_only_ratio": link_only_ratio,
        "low_engagement_ratio": low_engagement_ratio,
        "repetitive_ratio": repetitive_ratio,
        "repetitive_token_ratio": repetitive_token_ratio,
        "duplicate_ratio": duplicate_ratio,
        "followers_count": followers_count,
    }

    return score, details


def load_known_bots():
    path = Path(__file__).resolve().parent / "known_bots.txt"
    if not path.exists():
        return set()
    handles = set()
    for line in path.read_text().splitlines():
        h = line.strip().lstrip("@")
        if h:
            handles.add(h.lower())
    return handles


def known_bot_boost(username, known_bots):
    # Deprecating explicit list boost in favor of heuristics; keep for compatibility.
    return 0.0


def username_bot_hint(username):
    if not username:
        return 0.0
    name = username.lower()
    if "bot" in name:
        return 0.25
    if "bt" in name:
        return 0.12
    return 0.0


def display_name_bot_hint(display_name):
    if not display_name:
        return 0.0
    name = str(display_name).lower()
    if "bot" in name:
        return 0.15
    return 0.0


def combine_profile_scores(ml_score, heuristic_score, heuristic_weight=0.6):
    weight = max(0.0, min(1.0, heuristic_weight))
    ml_weight = 1.0 - weight
    return (ml_score * ml_weight) + (heuristic_score * weight)
