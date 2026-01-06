import json
import os
import time
from dataclasses import dataclass

import requests
import urllib3

import tweepy
from config import Config

CACHE_DIR = os.path.join(os.getcwd(), "cache")
COOLDOWN_PATH = os.path.join(CACHE_DIR, "client_cooldowns.json")


class ClientCooldownStore:
    def __init__(self, path, cooldown_seconds):
        self.path = path
        self.cooldown_seconds = cooldown_seconds
        self.state = {"last_used": {}, "last_index": -1}
        self._load()

    def _load(self):
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return

        if isinstance(data, dict):
            if isinstance(data.get("last_used"), dict):
                self.state["last_used"] = data["last_used"]
            if isinstance(data.get("last_index"), int):
                self.state["last_index"] = data["last_index"]

        self._prune_expired()

    def _save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2)

    def _prune_expired(self):
        now = time.time()
        changed = False
        for name, ts in list(self.state["last_used"].items()):
            try:
                if now - float(ts) >= self.cooldown_seconds:
                    del self.state["last_used"][name]
                    changed = True
            except (TypeError, ValueError):
                del self.state["last_used"][name]
                changed = True

        if changed:
            self._save()

    @property
    def last_index(self):
        return self.state.get("last_index", -1)

    def set_last_index(self, index):
        self.state["last_index"] = int(index)
        self._save()

    def mark_used(self, name):
        self.state["last_used"][name] = time.time()
        self._save()

    def clear_client(self, name):
        if name in self.state["last_used"]:
            del self.state["last_used"][name]
            self._save()

    def seconds_until_available(self, name):
        ts = self.state["last_used"].get(name)
        if ts is None:
            return 0
        try:
            elapsed = time.time() - float(ts)
        except (TypeError, ValueError):
            return 0
        remaining = self.cooldown_seconds - elapsed
        return max(0, int(remaining))

    def is_available(self, name):
        return self.seconds_until_available(name) <= 0


@dataclass
class TwitterCredentials:
    name: str
    api_key: str
    api_secret: str
    access_token: str
    access_token_secret: str
    bearer_token: str

    @classmethod
    def from_dict(cls, data):
        return cls(
            name=data.get("name"),
            api_key=data.get("api_key"),
            api_secret=data.get("api_secret"),
            access_token=data.get("access_token"),
            access_token_secret=data.get("access_token_secret"),
            bearer_token=data.get("bearer_token"),
        )


class TwitterClient:
    def __init__(self, credentials):
        self.credentials = credentials
        self.last_rate_limited = False
        self.client = tweepy.Client(
            bearer_token=credentials.bearer_token,
            consumer_key=credentials.api_key,
            consumer_secret=credentials.api_secret,
            access_token=credentials.access_token,
            access_token_secret=credentials.access_token_secret,
            wait_on_rate_limit=False  # handle rate limit manually to avoid long internal sleeps
        )

    def get_user_details(self, username):
        """Fetches user details (ID, Verified status, metrics)."""
        self.last_rate_limited = False
        retries = 3
        backoff = 2
        for attempt in range(1, retries + 1):
            try:
                response = self.client.get_user(
                    username=username,
                    user_fields=["id", "username", "name", "verified", "public_metrics", "created_at"]
                )
                if response.data:
                    return response.data
                print(f"User not found: {username}")
                return None
            except tweepy.TooManyRequests:
                print("Rate limit exceeded (user).")
                self.last_rate_limited = True
                return None
            except (requests.exceptions.SSLError, urllib3.exceptions.SSLError) as e:
                if attempt == retries:
                    print(f"SSL Error (get_user) after {attempt} attempts: {e}")
                    return None
                sleep_for = backoff * attempt
                print(f"SSL Error (get_user). Retry {attempt}/{retries} in {sleep_for}s...")
                time.sleep(sleep_for)
                continue
            except Exception as e:
                print(f"API Error (get_user): {e}")
                return None

    def get_recent_tweets(self, user_id, max_results=5):
        """Fetches recent tweets for feature extraction."""
        retries = 3
        backoff = 2
        max_results = max(5, min(int(max_results or 5), 100))
        self.last_rate_limited = False
        for attempt in range(1, retries + 1):
            try:
                response = self.client.get_users_tweets(
                    id=user_id,
                    max_results=max_results,
                    tweet_fields=["created_at", "public_metrics", "entities", "text", "lang"],
                    exclude=["retweets", "replies"]
                )
                if response.data:
                    return response.data
                return []
            except tweepy.TooManyRequests:
                print("Rate limit exceeded (tweets).")
                self.last_rate_limited = True
                return None
            except (requests.exceptions.SSLError, urllib3.exceptions.SSLError) as e:
                if attempt == retries:
                    print(f"SSL Error (get_tweets) after {attempt} attempts: {e}")
                    return []
                sleep_for = backoff * attempt
                print(f"SSL Error (get_tweets). Retry {attempt}/{retries} in {sleep_for}s...")
                time.sleep(sleep_for)
                continue
            except Exception as e:
                print(f"API Error (get_tweets): {e}")
                return []

    @staticmethod
    def get_mock_data(username):
        """Generates mock data for testing without consuming API quota."""
        from collections import namedtuple

        # Simple structs to mimic Tweepy objects
        User = namedtuple("User", ["id", "username", "name", "verified", "public_metrics", "created_at"])
        Tweet = namedtuple("Tweet", ["text", "entities", "public_metrics", "lang"])

        # Determine if it's a mock bot or human
        is_bot_like = "bot" in username.lower()

        user = User(
            id=12345,
            username=username,
            name=f"Test {username}",
            verified=False if is_bot_like else True,
            public_metrics={
                "followers_count": 42 if is_bot_like else 5000000,  # Bot: Low followers
                "following_count": 3000 if is_bot_like else 200,    # Bot: Mass following
                "tweet_count": 50000,
            },
            # Bot: New account (2025), Human: Old account (2015)
            created_at="2025-09-01T00:00:00.000Z" if is_bot_like else "2015-01-01T00:00:00.000Z"
        )

        # Mock Tweets
        tweets = []
        for i in range(5):
            text = (
                "Crypto giveaway! Click here http://spam.link"
                if is_bot_like
                else f"This is a normal tweet number {i}. Space exploration is cool."
            )
            tweets.append(Tweet(
                text=text,
                entities={"hashtags": [{"tag": "crypto"}]} if is_bot_like else {},
                public_metrics={"retweet_count": 0 if is_bot_like else 1000},
                lang="en"
            ))

        return user, tweets


@dataclass
class TwitterClientSession:
    name: str
    client: TwitterClient

    def get_user_details(self, username):
        return self.client.get_user_details(username)

    def get_recent_tweets(self, user_id, max_results=10):
        return self.client.get_recent_tweets(user_id, max_results=max_results)


class TwitterClientPool:
    def __init__(self, cooldown_minutes=None, state_path=None):
        Config.validate()
        cooldown = cooldown_minutes if cooldown_minutes is not None else Config.CLIENT_COOLDOWN_MINUTES
        self.cooldown_seconds = max(int(cooldown), 0) * 60
        self.state = ClientCooldownStore(state_path or COOLDOWN_PATH, self.cooldown_seconds)

        self.clients = {}
        for item in Config.CLIENTS:
            credentials = TwitterCredentials.from_dict(item)
            if not credentials.bearer_token:
                print(f"WARNING: Client '{credentials.name}' missing bearer token. Skipping.")
                continue
            self.clients[credentials.name] = TwitterClient(credentials)

        seen = set()
        ordered = []
        for name in Config.CLIENT_ORDER:
            if name in self.clients and name not in seen:
                ordered.append(name)
                seen.add(name)

        if not ordered:
            ordered = list(self.clients.keys())

        self.order = ordered

    @property
    def has_clients(self):
        return bool(self.clients)

    @property
    def client_count(self):
        return len(self.clients)

    def acquire_client(self):
        if not self.order:
            return None, None

        start_index = (self.state.last_index + 1) % len(self.order)
        for offset in range(len(self.order)):
            idx = (start_index + offset) % len(self.order)
            name = self.order[idx]
            if self.state.is_available(name):
                self.state.mark_used(name)
                self.state.set_last_index(idx)
                return TwitterClientSession(name=name, client=self.clients[name]), 0

        wait_seconds = min(self.state.seconds_until_available(name) for name in self.order)
        return None, wait_seconds

    def release_client(self, name):
        # Clear cooldown for a specific client (used when we want to retry immediately)
        self.state.clear_client(name)

    @staticmethod
    def get_mock_data(username):
        return TwitterClient.get_mock_data(username)
