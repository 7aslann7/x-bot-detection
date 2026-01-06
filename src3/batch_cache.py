import argparse
import re
import time

from twitter_client import TwitterClientPool
from cache_utils import cache_exists, save_cache

HANDLE_RE = re.compile(r"^[A-Za-z0-9_]{1,15}$")


def load_usernames(path):
    seen = set()
    usernames = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("@"):
                line = line[1:]
            if not HANDLE_RE.match(line):
                print(f"Skipping invalid username: {line}")
                continue
            key = line.lower()
            if key in seen:
                continue
            seen.add(key)
            usernames.append(line)
    return usernames


def main():
    parser = argparse.ArgumentParser(description="Batch cache Twitter/X accounts.")
    parser.add_argument(
        "--input",
        default="usernames_80.txt",
        help="Text file with one username per line.",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=None,
        help="Number of recent tweets to fetch per account (default: env TWEETS_PER_USER or 5).",
    )
    parser.add_argument(
        "--cache-empty",
        action="store_true",
        help="Cache even if no tweets are returned.",
    )
    args = parser.parse_args()

    from config import Config

    pool = TwitterClientPool()
    if not pool.has_clients:
        print("No API clients configured. Exiting.")
        return

    usernames = load_usernames(args.input)
    if not usernames:
        print("No valid usernames found.")
        return

    total = len(usernames)
    per_user = args.max_results if args.max_results is not None else Config.TWEETS_PER_USER
    for index, username in enumerate(usernames, start=1):
        if cache_exists(username):
            print(f"[{index}/{total}] Cache exists, skipping: {username}")
            continue

        session = None
        while session is None:
            session, wait_seconds = pool.acquire_client()
            if session:
                break
            if wait_seconds is None:
                print("No API clients available. Exiting.")
                return
            wait_seconds = max(1, int(wait_seconds))
            print(f"All clients in cooldown. Waiting {wait_seconds}s...")
            time.sleep(wait_seconds)

        print(f"[{index}/{total}] Fetching {username} via {session.name}...")
        user_details = session.get_user_details(username)
        if session.client.last_rate_limited:
            print(f"[{index}/{total}] Rate limit on user lookup. Skipping wait and moving on.")
            pool.release_client(session.name)
            continue
        if not user_details:
            print(f"[{index}/{total}] User not found: {username}")
            cooldown = max(1, int(pool.cooldown_seconds))
            print(f"[{index}/{total}] Waiting {cooldown}s before continuing (user not found).")
            time.sleep(cooldown)
            continue

        recent_tweets = session.get_recent_tweets(user_details.id, max_results=per_user)
        if recent_tweets is None:
            if session.client.last_rate_limited:
                print(f"[{index}/{total}] Rate limit on tweets. Skipping wait and moving on.")
                pool.release_client(session.name)
            else:
                cooldown = max(60, pool.cooldown_seconds)
                print(f"[{index}/{total}] Rate limit hit. Sleeping {cooldown}s before continuing.")
                time.sleep(cooldown)
            continue
        if recent_tweets or args.cache_empty:
            save_cache(username, user_details, recent_tweets)
            print(f"[{index}/{total}] Cached {username} ({len(recent_tweets)} tweets).")
        else:
            print(f"[{index}/{total}] No tweets for {username}; cache skipped.")

    print("Batch caching complete.")


if __name__ == "__main__":
    main()
