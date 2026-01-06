import pandas as pd

class FeatureExtractor:
    """
    Converts raw API data (Tweepy User and Tweet objects) 
    into a Pandas DataFrame format suitable for the ML model.
    """

    @staticmethod
    def process_data(user_obj, tweets_list):
        data_rows = []
        
        # --- User-level features ---
        verified_flag = 1 if user_obj.verified else 0
        
        # Follower & Following Counts
        metrics = user_obj.public_metrics or {}
        followers_count = metrics.get('followers_count', 0)
        
        # Account Age Calculation
        account_age_years = 0
        if user_obj.created_at:
            # Remove timezone info for calculation
            created_at = pd.to_datetime(user_obj.created_at).replace(tzinfo=None)
            now = pd.Timestamp.now().replace(tzinfo=None)
            diff = now - created_at
            account_age_years = diff.days / 365.0
        
        for tweet in tweets_list:
            # 1. Tweet Length
            tweet_text = tweet.text or ""
            tweet_length = len(tweet_text)
            
            # 2. Hashtag Count
            hashtag_count = 0
            if tweet.entities and 'hashtags' in tweet.entities:
                hashtag_count = len(tweet.entities['hashtags'])
            
            # 3. Mention Count
            mention_count = 0
            if tweet.entities and 'mentions' in tweet.entities:
                mention_count = len(tweet.entities['mentions'])
            
            # 4. Retweet Count
            t_metrics = tweet.public_metrics or {}
            retweet_count = t_metrics.get('retweet_count', 0)
            
            row = {
                "User ID": user_obj.id,
                "Username": user_obj.username,
                "Tweet": tweet_text,
                "retweet_count": retweet_count,
                "mention_count": mention_count,
                "tweet_length": tweet_length,
                "hashtag_count": hashtag_count,
                "verified_flag": verified_flag,
                "followers_count": followers_count,
                "account_age_years": account_age_years
            }
            data_rows.append(row)
            
        return pd.DataFrame(data_rows)

    @staticmethod
    def get_feature_columns():
        # Columns expected by the model
        return [
            "retweet_count",
            "mention_count",
            "tweet_length",
            "hashtag_count",
            "verified_flag",
            "followers_count",
            "account_age_years"
        ]