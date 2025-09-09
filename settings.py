# settings.py
from datetime import datetime, timedelta, timezone

HELIUS_API_KEY = "b224eb7d-83ab-443e-af1e-b08e79f12b83"
MORALIS_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJub25jZSI6IjNiZTBhNzRiLTZkZDYtNDU1YS1iODhmLWNmZmY2ZTBiMmNmNCIsIm9yZ0lkIjoiMjcxOTE4IiwidXNlcklkIjoiMjc2OTk3IiwidHlwZUlkIjoiYmZmYjE2OWMtZDEyYy00YWQ0LTkzZWYtMjYwZDFiMzEzYmNkIiwidHlwZSI6IlBST0pFQ1QiLCJpYXQiOjE3NDU0ODY3NDEsImV4cCI6NDkwMTI0Njc0MX0.WD6pKOr2PQto9o69_oW9qjGifZXFf6EWJOVY-DuaGVE"

API_ID = 27444549
API_HASH = "0e422bdddacbe8b4212c4ebcc17e0153"
PHONE_NUMBER = "+33668770384"  # For user accounts

TELEGRAM_API_ID = 27444549
TELEGRAM_API_HASH = "0e422bdddacbe8b4212c4ebcc17e0153"
BOT_TOKEN = "backtest"

TELEGRAM_SESSION_NAME = "backtest"

# Target Telegram Channel
# Can be a username (e.g., '@channelusername') or a join link (e.g., 'https://t.me/joinchat/...')
# or channel ID if your bot is already a member and knows it.
TARGET_TELEGRAM_CHANNEL = "@GMGN_sol_bot"  # Example, replace with your target channel

# OHLCV Fetching Parameters
OHLCV_NETWORK = "mainnet"
OHLCV_TIMEFRAME = "1s"
# Duration in seconds to fetch OHLCV data from the contract post time
# Example: 3600 seconds = 1 hour
OHLCV_FETCH_DURATION_SECONDS = 3600

TARGET_CHANNEL_ID = None
TARGET_CHANNEL_USERNAME = "@googoocalls"

TRACKING_DURATION = timedelta(minutes=60)
DATA_REST_UPDATE = 1
TRACKING_DURATION_CONFIG = timedelta(minutes=60)
DATA_REST_UPDATE_CONFIG = 1
SIMULATION_ENABLED = True
SIM_INITIAL_BALANCE_USD = 1000
SIM_MAX_RISK_PER_TRADE_PERCENTAGE = 0.15
SIM_MIN_TRADE_USD = 40
SIM_RISK_PER_TRADE_PERCENTAGE = 0.05

MAX_TOP_HOLDER_PERCENTAGE = 8.0
MIN_BUY_VOLUME_5M_USD = 10000
MIN_HOLDER_MCAP_DIVISOR = 1000
MAX_INSIDER_WALLETS_IN_TOP_10 = 3

PRIVATE_KEY = "4nBdQi81ZRNA5bqiisRCkwdGQki8bEDMoeLcGkwDdG54z5BhSrHH812Nadkone2FVSEcZNQG68ZCHjA2XwGUPWRN"

SIM_SLIPPAGE_PERCENT_LIVE_CONFIG = 0.05


# settings.py
# ... other settings ...
SOL_USD_MIN_PRICE = 150.0  # Minimum expected SOL price
SOL_USD_MAX_PRICE = 180.0  # Maximum expected SOL price
SOL_USD_MAX_CHANGE_PCT = 4.0  # Max % change in SOL price per fetch (e.g., 30%)

DATA_TRACKING_DURATION_DAYS = 7
MIN_BATCH_TOKENS = 5
ML_THRESHOLD_ENTRY = 0.10
ML_THRESHOLD_EXIT = 0.3
MIN_THRESHOLD_GAIN = 0.1
NUM_DCAS = 3


STRATEGIES_CONFIG = [
    {
        "name": "default_global_strategy",
        "model_file": "optimized_strat.joblib",
        "buy_confidence_threshold": 0.60,  # <--- SET YOUR DESIRED THRESHOLD HERE
        "sim_max_trades_per_token": 3,  # Or whatever you prefer
        "tp_percentage_sim": 0.15,  # Or whatever you prefer
        "sl_percentage_sim": 0.05,  # Or whatever you prefer
        "sell_confidence_threshold_ml": 0.60,  # Or whatever you prefer
        "min_age_for_entry_monitor": 4.0,  # Or whatever you prefer
        "reentry_cooldown_minutes": 0.30,  # Or whatever you prefer
    }
]
