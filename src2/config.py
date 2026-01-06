import os
from dotenv import load_dotenv

# Load .env file
load_dotenv()

class Config:
    API_KEY = os.getenv("X_API_KEY")
    API_SECRET = os.getenv("X_API_SECRET")
    ACCESS_TOKEN = os.getenv("X_ACCESS_TOKEN")
    ACCESS_TOKEN_SECRET = os.getenv("X_ACCESS_TOKEN_SECRET")
    BEARER_TOKEN = os.getenv("X_BEARER_TOKEN")

    # Validation
    @staticmethod
    def validate():
        if not Config.BEARER_TOKEN:
            print("WARNING: Bearer Token not found in .env file! API calls will fail.")