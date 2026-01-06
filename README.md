# X Bot Detection (Hybrid)

Hybrid Twitter/X bot detection pipeline combining profile-based ML features, heuristic signals, lightweight NLP, and optional batch caching.

## Project layout
- `src4/` – current runnable app (analysis CLI, cache reporting). Uses cache first; falls back to API if configured.
- `src3/` – batch caching/rotation tooling to fetch and store user JSONs.
- `models/` – pre-trained profile/NLP models.
- `data/` – training CSVs (profile) and tweet corpora (NLP).
- `src4/cache/` – cached user snapshots (JSON). No API call is made when a username is already cached.

## Quick start (analysis CLI)
```bash
cd src4
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp ../src3/.env .env   # or create your own with the keys below
python main.py
```

### .env keys (single client example)
```
X_API_KEY=your_key
X_API_SECRET=your_secret
X_ACCESS_TOKEN=your_access_token
X_ACCESS_TOKEN_SECRET=your_access_secret
X_BEARER_TOKEN=your_bearer
X_CLIENT_COOLDOWN_MINUTES=16
TWEETS_PER_USER=5
PROFILE_HEURISTIC_WEIGHT=0.9
FLAGGED_BOT_THRESHOLD=0.54
SHOW_PROFILE_FACTORS=true
```

## Usage tips
- Cache-first: When you enter a username, the CLI loads from `src4/cache` if present (no API call). If not cached and no API clients are configured, it warns and skips.
- Borderline band: Final bot probability <0.48 → Human, 0.48–0.54 → Borderline/Suspicious, ≥0.54 → Likely Bot.
- Batch cache (optional, in `src3`): `python batch_cache.py --input usernames_80.txt` rotates clients and writes JSONs into `src3/cache`.
- Reports: `python dump_cache_reports.py` (in `src4`) dumps all cached users’ scores to `cache_reports.txt`.

## Recommended GitHub repo fields
- **Name:** x-bot-detection
- **Description:** Hybrid Twitter/X bot detection with profile ML, NLP, heuristics, and cache-first analysis CLI.
- **Git ignore:** Python
- **License:** MIT (or choose your institution’s policy)

## Key components
- `main.py` – interactive analyzer (hybrid scoring, graph summary, cache-first).
- `profile_scoring.py` – heuristic signals (age, ratios, repetition/duplicates, promo/URL/hashtag, username/display-name bot hints).
- `nlp_model.py` – lightweight content classifier (TF-IDF + linear model).
- `batch_cache.py` (src3) – multi-client rotation + cooldown + cache writer.
- `dump_cache_reports.py` – generate text report for all cached users.

## Notes
- Network/API keys are not stored in the repo; populate `.env` locally.
- Rate limits: With a single token, expect 15–20 min windows; multi-client rotation in `src3` alleviates this.
- Cached JSONs live under `src4/cache`; delete a file to force a fresh fetch (when API is available).
