import tweepy
from config import Config

class TwitterClient:
    def __init__(self):
        Config.validate()
        # Initialize Tweepy Client (API v2)
        self.client = tweepy.Client(
            bearer_token=Config.BEARER_TOKEN,
            consumer_key=Config.API_KEY,
            consumer_secret=Config.API_SECRET,
            access_token=Config.ACCESS_TOKEN,
            access_token_secret=Config.ACCESS_TOKEN_SECRET,
            wait_on_rate_limit=True
        )

    def get_user_details(self, username):
        """Fetches user details (ID, Verified status, metrics)."""
        try:
            response = self.client.get_user(
                username=username,
                user_fields=['id', 'username', 'name', 'verified', 'public_metrics', 'created_at']
            )
            if response.data:
                return response.data
            else:
                print(f"User not found: {username}")
                return None
        except Exception as e:
            print(f"API Error (get_user): {e}")
            return None

    def get_recent_tweets(self, user_id, max_results=10):
        """Fetches recent tweets for feature extraction."""
        try:
            response = self.client.get_users_tweets(
                id=user_id,
                max_results=max_results,
                tweet_fields=['created_at', 'public_metrics', 'entities', 'text', 'lang'],
                exclude=['retweets', 'replies'] 
            )
            if response.data:
                return response.data
            else:
                return []
        except Exception as e:
            print(f"API Error (get_tweets): {e}")
            return []

    def get_mock_data(self, username):
        """Generates mock data for testing without consuming API quota."""
        from collections import namedtuple
        
        # Simple structs to mimic Tweepy objects
        User = namedtuple('User', ['id', 'username', 'name', 'verified', 'public_metrics', 'created_at'])
        Tweet = namedtuple('Tweet', ['text', 'entities', 'public_metrics', 'lang'])
        
        # Determine if it's a mock bot or human
        is_bot_like = "bot" in username.lower()
        
        user = User(
            id=12345,
            username=username,
            name=f"Test {username}",
            verified=False if is_bot_like else True,
            public_metrics={
                'followers_count': 42 if is_bot_like else 5000000, # Bot: Low followers
                'following_count': 3000 if is_bot_like else 200,   # Bot: Mass following
                'tweet_count': 50000,
            },
            # Bot: New account (2025), Human: Old account (2015)
            created_at="2025-09-01T00:00:00.000Z" if is_bot_like else "2015-01-01T00:00:00.000Z"
        )
        
        # Mock Tweets
        tweets = []
        for i in range(5):
            text = "Crypto giveaway! Click here http://spam.link" if is_bot_like else f"This is a normal tweet number {i}. Space exploration is cool."
            tweets.append(Tweet(
                text=text,
                entities={'hashtags': [{'tag': 'crypto'}]} if is_bot_like else {},
                public_metrics={'retweet_count': 0 if is_bot_like else 1000},
                lang="en"
            ))
            
        return user, tweets