import json
import os
from dotenv import load_dotenv

# Load .env file
load_dotenv()


def _get_any(item, keys):
    for key in keys:
        if key in item and item[key]:
            return item[key]
        lower = key.lower()
        if lower in item and item[lower]:
            return item[lower]
    return None


class Config:
    API_KEY = os.getenv("X_API_KEY")
    API_SECRET = os.getenv("X_API_SECRET")
    ACCESS_TOKEN = os.getenv("X_ACCESS_TOKEN")
    ACCESS_TOKEN_SECRET = os.getenv("X_ACCESS_TOKEN_SECRET")
    BEARER_TOKEN = os.getenv("X_BEARER_TOKEN")

    CLIENT_COOLDOWN_MINUTES = int(os.getenv("X_CLIENT_COOLDOWN_MINUTES", "15"))
    try:
        _tpu = int(os.getenv("TWEETS_PER_USER", "5"))
    except ValueError:
        _tpu = 5
    TWEETS_PER_USER = max(5, min(_tpu, 100))
    PROFILE_TRAIN_FILTER_NOISE = os.getenv("PROFILE_TRAIN_FILTER_NOISE", "true").lower() in (
        "1",
        "true",
        "yes",
    )
    try:
        PROFILE_HEURISTIC_WEIGHT = float(os.getenv("PROFILE_HEURISTIC_WEIGHT", "0.9"))
    except ValueError:
        PROFILE_HEURISTIC_WEIGHT = 0.9
    try:
        FLAGGED_BOT_THRESHOLD = float(os.getenv("FLAGGED_BOT_THRESHOLD", "0.54"))
    except ValueError:
        FLAGGED_BOT_THRESHOLD = 0.54
    SHOW_PROFILE_FACTORS = os.getenv("SHOW_PROFILE_FACTORS", "false").lower() in (
        "1",
        "true",
        "yes",
    )

    @staticmethod
    def _load_clients_from_json():
        raw = os.getenv("X_CLIENTS_JSON")
        if not raw:
            return []

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            print("WARNING: X_CLIENTS_JSON is not valid JSON. Ignoring.")
            return []

        if not isinstance(data, list):
            print("WARNING: X_CLIENTS_JSON must be a list. Ignoring.")
            return []

        clients = []
        for i, item in enumerate(data, start=1):
            if not isinstance(item, dict):
                continue
            clients.append({
                "name": _get_any(item, ["name"]) or f"client_{i}",
                "api_key": _get_any(item, ["api_key", "API_KEY", "X_API_KEY"]),
                "api_secret": _get_any(item, ["api_secret", "API_SECRET", "X_API_SECRET"]),
                "access_token": _get_any(item, ["access_token", "ACCESS_TOKEN", "X_ACCESS_TOKEN"]),
                "access_token_secret": _get_any(item, ["access_token_secret", "ACCESS_TOKEN_SECRET", "X_ACCESS_TOKEN_SECRET"]),
                "bearer_token": _get_any(item, ["bearer_token", "BEARER_TOKEN", "X_BEARER_TOKEN"]),
            })

        return clients

    @staticmethod
    def _load_clients_from_numbered():
        count_raw = os.getenv("X_CLIENT_COUNT") or os.getenv("X_CLIENTS_COUNT")
        indices = []

        if count_raw:
            try:
                count = int(count_raw)
            except ValueError:
                count = 0
            indices = list(range(1, max(count, 0) + 1))
        else:
            i = 1
            while True:
                has_any = any([
                    os.getenv(f"X_API_KEY_{i}"),
                    os.getenv(f"X_API_SECRET_{i}"),
                    os.getenv(f"X_ACCESS_TOKEN_{i}"),
                    os.getenv(f"X_ACCESS_TOKEN_SECRET_{i}"),
                    os.getenv(f"X_BEARER_TOKEN_{i}"),
                ])
                if not has_any:
                    break
                indices.append(i)
                i += 1

        clients = []
        for i in indices:
            clients.append({
                "name": os.getenv(f"X_CLIENT_NAME_{i}") or f"client_{i}",
                "api_key": os.getenv(f"X_API_KEY_{i}"),
                "api_secret": os.getenv(f"X_API_SECRET_{i}"),
                "access_token": os.getenv(f"X_ACCESS_TOKEN_{i}"),
                "access_token_secret": os.getenv(f"X_ACCESS_TOKEN_SECRET_{i}"),
                "bearer_token": os.getenv(f"X_BEARER_TOKEN_{i}"),
            })

        return clients

    @staticmethod
    def _load_single_client():
        if not any([Config.API_KEY, Config.API_SECRET, Config.ACCESS_TOKEN,
                    Config.ACCESS_TOKEN_SECRET, Config.BEARER_TOKEN]):
            return None

        return {
            "name": "client_1",
            "api_key": Config.API_KEY,
            "api_secret": Config.API_SECRET,
            "access_token": Config.ACCESS_TOKEN,
            "access_token_secret": Config.ACCESS_TOKEN_SECRET,
            "bearer_token": Config.BEARER_TOKEN,
        }

    @classmethod
    def load_clients(cls):
        clients = cls._load_clients_from_json()
        if clients:
            return clients

        clients = cls._load_clients_from_numbered()
        if clients:
            return clients

        single = cls._load_single_client()
        return [single] if single else []

    @classmethod
    def client_order(cls, clients):
        if not clients:
            return []

        order_raw = os.getenv("X_CLIENT_ORDER")
        if not order_raw:
            return [c["name"] for c in clients]

        tokens = [t.strip() for t in order_raw.split(",") if t.strip()]
        name_map = {c["name"]: c for c in clients}
        ordered = []

        for token in tokens:
            if token.isdigit():
                idx = int(token) - 1
                if 0 <= idx < len(clients):
                    ordered.append(clients[idx]["name"])
            elif token in name_map:
                ordered.append(token)

        # Fallback to default order if parsing failed
        return ordered if ordered else [c["name"] for c in clients]

    @classmethod
    def validate(cls):
        if not cls.CLIENTS:
            print("WARNING: No API clients found in .env. Only Mock mode is available.")
            return

        for client in cls.CLIENTS:
            if not client.get("bearer_token"):
                print(f"WARNING: Client '{client.get('name', 'unknown')}' missing bearer token.")


Config.CLIENTS = Config.load_clients()
Config.CLIENT_ORDER = Config.client_order(Config.CLIENTS)
