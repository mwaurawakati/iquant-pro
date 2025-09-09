# --- START OF FULLY MODIFIED dynamic_token_monitor.py (Data Collection Only) ---
import asyncio
import atexit
import base64
import csv
import json
import os
import struct
import time
import traceback
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import colorama

# matplotlib.use("Agg") # Not needed
# import matplotlib.pyplot as plt # Not needed
import numpy as np
import pandas as pd
import requests
import ta
import websockets

# Removed joblib for ML
# Removed matplotlib for portfolio plotting
from colorama import Back, Fore, Style

# Removed xgboost for ML
# Removed sklearn for ML/scaling/imputing

# --- Settings & Configuration ---
try:
    # Removed simulation settings: SIM_INITIAL_BALANCE_USD, SIM_MAX_RISK_PER_TRADE_PERCENTAGE, SIM_MIN_TRADE_USD, SIM_RISK_PER_TRADE_PERCENTAGE, SIMULATION_ENABLED
    # Removed STRATEGIES_CONFIG
    from settings import DATA_REST_UPDATE as DATA_REST_UPDATE_CONFIG
    from settings import HELIUS_API_KEY, MORALIS_API_KEY
    from settings import TRACKING_DURATION as TRACKING_DURATION_CONFIG
except ImportError:
    print("[WARN] settings.py not found or incomplete. Using ENV vars or defaults.")
    # Using placeholder keys if settings.py is not found or keys are not set
    # In a real-world scenario, you should load these securely (e.g., from ENV vars or config files)
    # It's recommended to use environment variables like os.environ.get("HELIUS_API_KEY")
    # instead of hardcoding or using potentially sensitive defaults shown below.
    HELIUS_API_KEY = os.environ.get(
        "HELIUS_API_KEY", "YOUR_DEFAULT_HELIUS_KEY"
    )  # Replace or use ENV
    MORALIS_API_KEY = os.environ.get(
        "MORALIS_API_KEY", "YOUR_DEFAULT_MORALIS_KEY"
    )  # Replace or use ENV

    TRACKING_DURATION_CONFIG = None
    DATA_REST_UPDATE_CONFIG = None

    # Simulation is explicitly disabled in this version
    SIMULATION_ENABLED = False
    # Removed default settings for simulation and filters


SERVER_HOST = "127.0.0.1"
SERVER_PORT = 12345  # Choose an available port
clients = []  # List to store connected client writer streams


# --- New functions for server and broadcasting ---
async def handle_client(reader, writer):
    """Handles a new client connection."""
    addr = writer.get_extra_info("peername")
    print(f"[IPC SERVER] New connection from {addr}")
    clients.append(writer)
    try:
        # Keep the connection open but we don't expect client to send much
        # In a more complex setup, you might read from the client
        while True:
            data = await reader.read(100)  # Read a small amount to detect disconnect
            if not data:  # Client disconnected
                break
            # You could process data from client here if needed
    except ConnectionResetError:
        print(f"[IPC SERVER] Connection reset by {addr}")
    except asyncio.CancelledError:
        print(f"[IPC SERVER] Client handler for {addr} cancelled.")
    except Exception as e:
        print(f"[IPC SERVER] Error with client {addr}: {e}")
    finally:
        print(f"[IPC SERVER] Closing connection with {addr}")
        clients.remove(writer)
        writer.close()
        await writer.wait_closed()


async def broadcast_message(message_dict):
    """Sends a JSON message to all connected clients."""
    if not clients:
        return

    message_json = json.dumps(message_dict) + "\n"  # Add newline as a delimiter
    message_bytes = message_json.encode("utf-8")

    disconnected_clients = []
    for writer in clients:
        try:
            writer.write(message_bytes)
            await writer.drain()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError) as e:
            print(
                f"[IPC SERVER] Client disconnected or error during broadcast: {writer.get_extra_info('peername')} - {e}"
            )
            disconnected_clients.append(writer)
        except Exception as e:
            print(
                f"[IPC SERVER] Unexpected error during broadcast to {writer.get_extra_info('peername')}: {e}"
            )
            disconnected_clients.append(writer)  # Also remove on other errors

    # Remove disconnected clients
    for client_writer in disconnected_clients:
        if client_writer in clients:
            clients.remove(client_writer)
            try:
                client_writer.close()
                await client_writer.wait_closed()
            except:
                pass  # Ignore errors during close


# --- File Paths & Constants ---
GRADUATED_TOKENS_FILE = "graduated_tokens.txt"
PROCESSED_TOKENS_LOG_FILE = "processed_tokens_log.txt"
# Changed CSV report file name to be more descriptive for data collection
CSV_REPORT_FILE = "logdatasafe.csv"

# Removed ML/Sim related files
# MODEL_FILE = "optimized_strat.joblib"
# SIMULATION_TRADES_FILE = "newsim.csv"
# ML_SIGNALS_LOG_FILE = "ml_logsnew.csv"
# PORTFOLIO_TRADES_WITH_DELAY_LOG_FILE = "portfolio_trades_with_delay_log.csv"
# TRADE_EXECUTION_DELAY_SECONDS = 1.3 # Not used without simulation

SOL_MINT_ADDRESS = "So11111111111111111111111111111111111111112"
USDC_MINT_ADDRESS = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
USDT_MINT_ADDRESS = "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB"

# --- Timing & Thresholds ---
TRACKING_DURATION = (
    TRACKING_DURATION_CONFIG
    if TRACKING_DURATION_CONFIG is not None
    else timedelta(minutes=60)  # Default tracking duration if not in settings
)
DATA_REST_UPDATE_INTERVAL = (
    DATA_REST_UPDATE_CONFIG
    if DATA_REST_UPDATE_CONFIG is not None
    else 1  # Interval in seconds for REST API calls (DexScreener, Moralis Analytics/Holders)
)
TOKEN_DISCOVERY_INTERVAL = 0.2  # Interval in seconds to check graduated_tokens.txt

# --- Globals & Caches ---
tracked_tokens = {}  # Stores data for each token being tracked {token_mint: {...}}
initial_line_count = 0  # For tracking progress in graduated_tokens.txt
current_sol_usd_price = 0.0
sol_usd_price_last_updated = datetime.min.replace(tzinfo=timezone.utc)
HELIUS_WS_URI = (
    f"wss://rpc.helius.xyz/?api-key={HELIUS_API_KEY}" if HELIUS_API_KEY else ""
)
MAX_TOP_HOLDERS_IN_CSV = 20  # Number of top holders to include in the CSV snapshot
moralis_batch_prices_cache = {}
moralis_batch_prices_last_fetched = datetime.min.replace(tzinfo=timezone.utc)
MORALIS_BATCH_PRICE_CACHE_DURATION_MINUTES = (
    1  # How long to cache Moralis batch price calls
)

# --- ML Globals (Removed) ---
# LOADED_STRATEGIES = []
# TRAINED_MODEL = None
# SCALER = None
# IMPUTER = None
# MODEL_FEATURES = None # Kept this global as TA calculation refers to it (implicitly decides which TAs to calculate)
MODEL_FEATURES = []  # Set to empty list since no model is loaded in this mode
# CONFIG_PARAMS_FROM_BUNDLE = {}

# --- Simulation Parameters (Removed) ---
# BUY_CONFIDENCE_THRESHOLD = 0.60
# SIM_TP_PERCENTAGE = 0.25
# SIM_SL_PERCENTAGE = 0.05
# SIM_MAX_TRADES_PER_TOKEN = 3
# SIM_REENTRY_COOLDOWN_MINUTES = 5.0
# MIN_AGE_FOR_ENTRY_MONITOR = 4.0
# SELL_CONFIDENCE_THRESHOLD = 0.60

# --- Filters (Removed) ---
# MIN_MCAP_TO_CONTINUE_TRACKING_USD = 10000.0
# MIN_BUY_VOLUME_5M_USD = 1000.0
# MAX_TOP_HOLDER_PERCENTAGE = 6.0
# MIN_HOLDER_MCAP_DIVISOR = 200.0
# MAX_INSIDER_WALLETS_IN_TOP_10 = 2

# --- Live Simulation State (Removed) ---
# live_sim_trade_counts = defaultdict(lambda: defaultdict(int))
# live_sim_last_sell_timestamps = {}
# pending_trade_tasks = {}
# FIXED_SIM_INITIAL_BALANCE_USD = 1000.0
# FIXED_SIM_RISK_PER_TRADE_PERCENTAGE = 0.05
# FIXED_SIM_MAX_RISK_PER_TRADE_PERCENTAGE = 0.15
# FIXED_SIM_MIN_TRADE_USD = 40.0
# FIXED_SIM_MAX_BUY_AS_PERCENT_OF_MCAP = 0.02
# FIXED_SIM_BUY_AMOUNT_USD = 50.0

# portfolio_manager = None # Explicitly None as SIMULATION_ENABLED is False

# Define CSV Report Fieldnames - Updated to reflect data collection focus
# Removed Sim/ML specific fields that are no longer relevant
CSV_FIELDNAMES_BASE = [
    "report_timestamp_utc",
    "token_mint",
    "symbol",
    "name",
    "tracking_start_utc",
    "tracking_end_utc",  # This will be populated when tracking stops
    "time_since_detection_seconds",  # Time elapsed since tracking started
    "pair_created_at_utc",
    "approx_time_to_graduate_seconds",  # Time from pair creation to token detection
    "price_at_detection_usd",  # Price when token was first detected
    "pre_detection_ath_usd",  # ATH from pair creation to detection time
    "pre_detection_atl_usd",  # ATL from pair creation to detection time
    "pre_detection_volume_usd",  # Volume from pair creation to detection time
    "pre_detection_candles_count",  # Number of candles used for pre-detection history
    "current_usd_price_ws",  # Current price from WS subscription
    "current_usd_price_dexscreener",  # Current price from DexScreener API
    "current_usd_price_moralis",  # Current price from Moralis batch price API
    "ath_usd_price_ws",  # ATH since tracking STARTED (based on WS price)
    "ath_timestamp_utc",
    "atl_usd_price_ws",  # ATL since tracking STARTED (based on WS price)
    "atl_timestamp_utc",
    "price_velocity_30s_pct",  # % price change in last 30s (from WS history)
    "time_to_100k_mcap_seconds",  # Time from detection to hitting $100k Mcap (based on WS price)
    "time_to_1m_mcap_seconds",  # Time from detection to hitting $1M Mcap (based on WS price)
    "price_delta_1m_ws",  # % price change in last 1 min (from WS history)
    "price_delta_5m_ws",  # % price change in last 5 min (from WS history)
    "price_delta_15m_ws",  # % price change in last 15 min (from WS history)
    "dexs_price_change_m5",  # From DexScreener API
    "dexs_price_change_h1",  # From DexScreener API
    "dexs_price_change_h6",  # From DexScreener API
    "dexs_price_change_h24",  # From DexScreener API
    "dexs_volume_m5",  # From DexScreener API
    "dexs_volume_h1",  # From DexScreener API
    "dexs_volume_h6",  # From DexScreener API
    "dexs_volume_h24",  # From DexScreener API
    "dexs_txns_m5_buys",  # From DexScreener API
    "dexs_txns_m5_sells",  # From DexScreener API
    "dexs_txns_h1_buys",  # From DexScreener API
    "dexs_txns_h1_sells",  # From DexScreener API
    "dexs_txns_h6_buys",  # From DexScreener API
    "dexs_txns_h6_sells",  # From DexScreener API
    "dexs_txns_h24_buys",  # From DexScreener API
    "dexs_txns_h24_sells",  # From DexScreener API
    "moralis_volume_5m",  # From Moralis Analytics API
    "moralis_volume_1h",  # From Moralis Analytics API
    "moralis_volume_6h",  # From Moralis Analytics API
    "moralis_volume_24h",  # From Moralis Analytics API
    "moralis_sell_volume_5m",  # From Moralis Analytics API
    "moralis_sell_volume_1h",  # From Moralis Analytics API
    "moralis_sell_volume_6h",  # From Moralis Analytics API
    "moralis_sell_volume_24h",  # From Moralis Analytics API
    "moralis_total_buyers_5m",  # From Moralis Analytics API
    "moralis_total_buyers_1h",  # From Moralis Analytics API
    "moralis_total_buyers_6h",  # From Moralis Analytics API
    "moralis_total_buyers_24h",  # From Moralis Analytics API
    "moralis_total_sellers_5m",  # From Moralis Analytics API
    "moralis_total_sellers_1h",  # From Moralis Analytics API
    "moralis_total_sellers_6h",  # From Moralis Analytics API
    "moralis_total_sellers_24h",  # From Moralis Analytics API
    "moralis_total_buys_5m",  # From Moralis Analytics API
    "moralis_total_buys_1h",  # From Moralis Analytics API
    "moralis_total_buys_6h",  # From Moralis Analytics API
    "moralis_total_buys_24h",  # From Moralis Analytics API
    "moralis_total_sells_5m",  # From Moralis Analytics API
    "moralis_total_sells_1h",  # From Moralis Analytics API
    "moralis_total_sells_6h",  # From Moralis Analytics API
    "moralis_total_sells_24h",  # From Moralis Analytics API
    "moralis_total_fdv",  # From Moralis Analytics API
    "moralis_total_holders",  # From Moralis Holders API
    "moralis_holder_change_5min_chg",  # From Moralis Holders API
    "moralis_holder_change_5min_pct",  # From Moralis Holders API
    "moralis_holder_change_1h_chg",  # From Moralis Holders API
    "moralis_holder_change_1h_pct",  # From Moralis Holders API
    "moralis_holder_change_6h_chg",  # From Moralis Holders API
    "moralis_holder_change_6h_pct",  # From Moralis Holders API
    "moralis_holder_change_24h_chg",  # From Moralis Holders API
    "moralis_holder_change_24h_pct",  # From Moralis Holders API
    "moralis_holder_change_3d_chg",  # From Moralis Holders API
    "moralis_holder_change_3d_pct",  # From Moralis Holders API
    "moralis_holder_change_7d_chg",  # From Moralis Holders API
    "moralis_holder_change_7d_pct",  # From Moralis Holders API
    "moralis_holder_change_30d_chg",  # From Moralis Holders API
    "moralis_holder_change_30d_pct",  # From Moralis Holders API
    "moralis_holder_dist_whales",  # From Moralis Holders API
    "moralis_holder_dist_sharks",  # From Moralis Holders API
    "moralis_holder_dist_dolphins",  # From Moralis Holders API
    "moralis_holder_dist_fish",  # From Moralis Holders API
    "moralis_holder_dist_octopus",  # From Moralis Holders API
    "moralis_holder_dist_crabs",  # From Moralis Holders API
    "moralis_holder_dist_shrimps",  # From Moralis Holders API
    "moralis_liquidity_usd",  # From Moralis Holders API
    "dexs_liquidity_usd",  # From DexScreener API
    "moralis_total_supply",  # From Moralis Metadata API (or Helius)
    "calculated_mcap_ws",  # Calculated from WS price * total supply
    "dexs_market_cap_reported",  # From DexScreener API
    "dexs_fdv",  # From DexScreener API
    "dexs_pair_address",  # The LP address provided from the file
    "dexs_dex_id",  # From DexScreener API for the provided LP
    "dexs_pair_age_mins",  # Calculated from DexScreener pairCreatedAt for the provided LP
    "ta_rsi_14_1m",  # TA indicators based on WS price history
    "ta_sma_20_1m",
    "ta_ema_20_1m",
    "ta_macd_line_1m",
    "ta_macd_signal_1m",
    "ta_bb_high_1m",
    "ta_bb_mid_1m",
    "ta_bb_low_1m",
    "ta_rsi_14_5m",
    "ta_sma_100_5m",
    "ta_ema_100_5m",
    "ta_macd_line_5m",
    "ta_macd_signal_5m",
    "ta_bb_high_5m",
    "ta_bb_mid_5m",
    "ta_bb_low_5m",
    "ta_rsi_14_15m",
    "ta_sma_300_15m",
    "ta_ema_300_15m",
    "ta_macd_line_15m",
    "ta_macd_signal_15m",
    "ta_bb_high_15m",
    "ta_bb_mid_15m",
    "ta_bb_low_15m",
    "ta_rsi_14_1h",
    "ta_sma_1200_1h",
    "ta_ema_1200_1h",
    "ta_macd_line_1h",
    "ta_macd_signal_1h",
    "ta_bb_high_1h",
    "ta_bb_mid_1h",
    "ta_bb_low_1h",
    "percent_held_by_top_10_excl_lp",  # Calculated from Helius holders + provided LP address
    "percent_held_by_top_20_excl_lp",  # Calculated from Helius holders + provided LP address
    "raw_pair_quote_mint",  # The quote mint address from the raw pair data (expecting SOL)
]
CSV_FIELDNAMES = CSV_FIELDNAMES_BASE[:]
# Add dynamic fields for individual top holders for CSV
for i in range(1, MAX_TOP_HOLDERS_IN_CSV + 1):
    CSV_FIELDNAMES.append(f"Holder_{i}_Pct_Excl_LP")
# Removed ML/Sim console fields from CSV_FIELDNAMES


def fmt_val(v, spec=None, default="N/A", pct=False, cur=False, ts=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return default
    if ts:
        return (
            (
                datetime.fromisoformat(v.replace("Z", "+00:00"))
                if isinstance(v, str)
                else v
            ).strftime("%H:%M:%S")
            if v
            else default
        )
    s_val = f"{v:{spec}}" if spec and isinstance(v, (int, float)) else str(v)
    if cur:
        s_val = f"${s_val}"
    if pct:
        s_val = f"{s_val}%"
    return s_val


# Removed simulation/ML specific logging functions
# def log_formatted_trade_signal(...)
# def log_delayed_trade_activity(...)
# def append_trade_to_csv(...)

# Removed Portfolio class and portfolio_manager instance


def count_lines_in_file(filepath):
    if not os.path.exists(filepath):
        return 0
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return sum(1 for _ in f)
    except Exception as e:
        print(f"[ERROR] Count lines {filepath}: {e}")
        traceback.print_exc()  # Added traceback
        return 0


def load_processed_tokens():
    """Loads the set of (token_mint, lp_address) strings that have already been processed."""
    processed = set()
    if os.path.exists(PROCESSED_TOKENS_LOG_FILE):
        try:
            with open(PROCESSED_TOKENS_LOG_FILE, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:  # Ensure it's not an empty line
                        # Expecting "token_mint,lp_address" format in the log file
                        if "," in line:  # Basic check for the expected format
                            processed.add(line)
                        # else:
                        # print(f"[WARN] Malformed line in {PROCESSED_TOKENS_LOG_FILE}: '{line}'") # Optional: log malformed lines
        except Exception as e:
            print(f"[ERROR] Failed to load {PROCESSED_TOKENS_LOG_FILE}: {e}")
            traceback.print_exc()
    return processed


# --- Modified function to read the token : pool : format ---
def get_new_tokens_from_graduated_file():
    """
    Reads token and LP address pairs from graduated_tokens.txt.
    Filters out tokens that have already been processed based on processed_tokens_log.txt.
    Returns a list of (token_mint, lp_address) tuples for new, unprocessed tokens.
    """
    # Removed global initial_line_count and save_offset() as offset logic is replaced
    global tracked_tokens  # To check against currently tracked tokens

    newly_discovered_tokens_with_lp = []
    expecting_pool_for_mint = None

    # Load the set of already processed "token_mint,lp_address" strings
    processed_token_lp_pairs = load_processed_tokens()
    # Keep track of pairs found in this specific scan to avoid duplicates from within graduated_tokens.txt itself
    found_in_this_scan = set()

    try:
        if not os.path.exists(GRADUATED_TOKENS_FILE):
            # print(f"[INFO] {GRADUATED_TOKENS_FILE} not found yet.") # Can be verbose if file appears later
            return newly_discovered_tokens_with_lp

        with open(GRADUATED_TOKENS_FILE, "r", encoding="utf-8") as f:
            all_lines = f.readlines()  # Read all lines every time

        # Process all lines
        for line_idx, line_content_raw in enumerate(all_lines):
            line_content = line_content_raw.strip()

            if not line_content or line_content.startswith(
                "#"
            ):  # Skip empty or comment lines
                continue

            current_line_number_for_log = line_idx + 1  # For logging purposes

            if line_content.startswith("token : "):
                if expecting_pool_for_mint is not None:
                    print(
                        f"[WARN] File read: Found 'token' line without a preceding 'pool' line for token {expecting_pool_for_mint[:6]}.. at line {current_line_number_for_log}. Skipping orphaned token."
                    )
                    expecting_pool_for_mint = None

                token_mint_candidate = line_content[len("token : ") :].strip()
                if (
                    32 <= len(token_mint_candidate) <= 44
                    and token_mint_candidate.isalnum()
                    and not token_mint_candidate.isdigit()
                ):
                    expecting_pool_for_mint = token_mint_candidate
                else:
                    print(
                        f"[WARN] File read: Invalid token address format: '{line_content[:80]}...' at line {current_line_number_for_log}."
                    )
                    expecting_pool_for_mint = None  # Reset if token format is invalid

            elif line_content.startswith("pool : "):
                if (
                    expecting_pool_for_mint is not None
                ):  # We have a preceding token_mint
                    lp_address_candidate = line_content[len("pool : ") :].strip()
                    if (
                        32 <= len(lp_address_candidate) <= 44
                        and lp_address_candidate.isalnum()
                        and not lp_address_candidate.isdigit()
                    ):
                        token_mint = (
                            expecting_pool_for_mint  # Use the stored token_mint
                        )

                        # Create a unique key for this pair (e.g., "token_mint,lp_address")
                        pair_key = f"{token_mint},{lp_address_candidate}"

                        # Check if:
                        # 1. The token_mint is not currently being tracked.
                        # 2. This specific pair_key has not already been fully processed and logged.
                        # 3. This specific pair_key has not already been added in this current scan (handles duplicates within graduated_tokens.txt).
                        if (
                            token_mint not in tracked_tokens
                            and pair_key not in processed_token_lp_pairs
                            and pair_key not in found_in_this_scan
                        ):

                            newly_discovered_tokens_with_lp.append(
                                (token_mint, lp_address_candidate)
                            )
                            found_in_this_scan.add(
                                pair_key
                            )  # Add to set for this scan to avoid re-adding duplicates from the same file read
                            # print(f"[INFO] File read: Identified new unprocessed pair: {token_mint[:6]}.. with LP {lp_address_candidate[:6]}.. at line {current_line_number_for_log}.")
                        # else:
                        # (Optional: Add debug prints here if needed to see why a pair was skipped)
                        # if token_mint in tracked_tokens:
                        #     print(f"DEBUG: Token {token_mint[:6]} at line {current_line_number_for_log} already tracked.")
                        # if pair_key in processed_token_lp_pairs:
                        #     print(f"DEBUG: Pair {pair_key} at line {current_line_number_for_log} already processed.")
                        # if pair_key in found_in_this_scan:
                        #      print(f"DEBUG: Pair {pair_key} at line {current_line_number_for_log} already found in this scan.")

                        expecting_pool_for_mint = None  # Reset after processing a pair
                    else:
                        print(
                            f"[WARN] File read: Invalid pool address format: '{line_content[:80]}...' at line {current_line_number_for_log}."
                        )
                        expecting_pool_for_mint = (
                            None  # Invalid LP, discard associated token
                        )
                else:
                    print(
                        f"[WARN] File read: Found 'pool' line without a preceding 'token' line at line {current_line_number_for_log}."
                    )
            else:
                print(
                    f"[WARN] File read: Unexpected line format: '{line_content[:80]}...' at line {current_line_number_for_log}."
                )
                if (
                    expecting_pool_for_mint is not None
                ):  # If we were waiting for a pool, this breaks the sequence
                    print(
                        f"[WARN] File read: Discarding token {expecting_pool_for_mint[:6]}.. due to unexpected line following it."
                    )
                    expecting_pool_for_mint = None

        if expecting_pool_for_mint is not None:  # If file ends after a "token :" line
            print(
                f"[WARN] File read: File ended while expecting a 'pool' line for token {expecting_pool_for_mint[:6]}.."
            )

    except Exception as e:
        print(f"[ERROR] Reading {GRADUATED_TOKENS_FILE}: {e}")
        traceback.print_exc()

    return newly_discovered_tokens_with_lp


# Removed ML Model Loading
# def load_trained_model(): ...
# def load_all_strategies(): ...


def initialize_csv():
    # Ensure CSV_FIELDNAMES is correctly populated from the global definition
    if not os.path.exists(CSV_REPORT_FILE):
        try:
            with open(CSV_REPORT_FILE, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=CSV_FIELDNAMES).writeheader()
            print(f"[INFO] Created new CSV report file: {CSV_REPORT_FILE}")
        except Exception as e:
            print(f"[ERROR] Failed to initialize CSV file {CSV_REPORT_FILE}: {e}")
            traceback.print_exc()


def append_to_csv(data_dict):
    row = {}
    for field in CSV_FIELDNAMES:
        v = data_dict.get(field)
        if hasattr(v, "item"):  # Handle numpy types
            row[field] = v.item()
        elif isinstance(v, (datetime, pd.Timestamp)):
            row[field] = v.isoformat()
        # --- START MODIFICATION FOR PRICE FIELDS ---
        elif isinstance(v, float):
            # Check if the field name suggests it's a USD price
            # You might need a more robust way to identify price fields if names vary
            if (
                "price" in field.lower()
                and "usd" in field.lower()
                or "_price_ws" in field.lower()
            ):
                if np.isnan(v) or np.isinf(v):  # Handle NaN or Inf
                    row[field] = None  # Or "N/A" or ""
                else:
                    # Format to a specific number of decimal places, e.g., 10 or 12 for small prices
                    # Adjust the number of decimal places (e.g., '.10f') as needed
                    row[field] = f"{v:.10f}"
            elif (
                "pct" in field.lower() or "change" in field.lower()
            ):  # For percentage fields
                if np.isnan(v) or np.isinf(v):
                    row[field] = None
                else:
                    row[field] = f"{v:.4f}"  # e.g., 4 decimal places for percentages
            else:  # For other floats that aren't prices or percentages
                row[field] = (
                    v  # Let CSV writer handle default float formatting or apply a general one
                )
        # --- END MODIFICATION FOR PRICE FIELDS ---
        else:
            row[field] = v

    try:
        file_exists = (
            os.path.exists(CSV_REPORT_FILE) and os.path.getsize(CSV_REPORT_FILE) > 0
        )
        with open(CSV_REPORT_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
    except Exception as e:
        print(
            f"[ERROR CSV DYNAMIC] Append: {e}. Data: {data_dict.get('token_mint', 'N/A')}"
        )
        traceback.print_exc()


def get_price_delta(price_history, current_time, current_price, minutes_ago):
    """
    Calculates the percentage price change from 'minutes_ago' to 'current_time'
    using the WS price history.
    """
    if not price_history or current_price is None or np.isnan(current_price):
        return None

    # Find the latest price entry at or before the target time
    target_time = current_time - timedelta(minutes=minutes_ago)

    # Ensure history is sorted by time (should be if appended chronologically)
    # price_history.sort(key=lambda x: x[0]) # Sorting is expensive, assume appended correctly

    # Find the most recent price point *at or before* the target time
    past_price_entry = None
    # Iterate backward for efficiency if history is large and sorted
    for ts, p_val in reversed(price_history):
        if p_val is not None and not np.isnan(p_val) and ts <= target_time:
            past_price_entry = p_val
            break  # Found the first valid price at or before the target time

    if (
        past_price_entry is not None and past_price_entry > 1e-18
    ):  # Avoid division by zero
        try:
            delta_pct = ((current_price - past_price_entry) / past_price_entry) * 100
            return round(delta_pct, 2)
        except Exception as e_delta_calc:
            # print(f"[ERROR PRICE DELTA] Calculation error: {e_delta_calc}") # Can be verbose
            return None  # Return None on calculation error
    elif past_price_entry is not None and past_price_entry <= 1e-18:
        # Past price was effectively zero or negative, delta is infinity or undefined
        return None  # Or some sentinel value like float('inf')

    # If no price point found at or before target time, cannot calculate delta
    return None


async def fetch_sol_usd_price_dexscreener():
    global current_sol_usd_price, sol_usd_price_last_updated
    if not MORALIS_API_KEY:
        # print("[WARN] Moralis API key not set for SOL/USD price fetch.") # Too verbose
        return current_sol_usd_price  # Return last known price

    # Moralis Endpoint for a single token's price
    url = f"https://solana-gateway.moralis.io/token/mainnet/{SOL_MINT_ADDRESS}/price"
    headers = {"X-API-Key": MORALIS_API_KEY, "Accept": "application/json"}
    try:
        async with asyncio.timeout(10):
            # Use asyncio.to_thread for synchronous requests.get call
            response = await asyncio.to_thread(requests.get, url, headers=headers)
        response.raise_for_status()  # Raise HTTPError for bad responses (4xx or 5xx)

        data = response.json()
        price = float(data.get("usdPrice", 0))

        if price is not None and price > 0:
            current_sol_usd_price, sol_usd_price_last_updated = price, datetime.now(
                timezone.utc
            )
            # print(f"[INFO] Updated SOL/USD price: ${current_sol_usd_price:.2f}") # Too verbose
        elif price is not None and price == 0:
            print(
                f"[WARN SOL PRICE] Moralis returned 0 price for SOL. Using last known price."
            )
        else:
            print(
                f"[WARN SOL PRICE] Moralis response missing usdPrice for SOL: {data}. Using last known price."
            )

        return current_sol_usd_price

    except requests.exceptions.Timeout:
        print("[WARN SOL PRICE] Request timeout fetching SOL/USD price from Moralis.")
    except requests.exceptions.RequestException as e:
        print(
            f"[WARN SOL PRICE] HTTP or other request error fetching SOL/USD price: {type(e).__name__} {e}"
        )
        # traceback.print_exc() # Optionally print traceback for debugging
    except json.JSONDecodeError:
        print(
            "[ERROR SOL PRICE] Failed to decode JSON response from Moralis SOL price endpoint."
        )
    except Exception as e:
        print(
            f"[ERROR SOL PRICE] Unexpected error fetching SOL/USD price: {type(e).__name__} {e}"
        )
        traceback.print_exc()  # Print traceback for unexpected errors

    return current_sol_usd_price  # Return last known price on error


async def periodically_update_sol_usd_price():
    while True:
        await fetch_sol_usd_price_dexscreener()
        await asyncio.sleep(60)  # Update every 60 seconds


async def fetch_moralis_batch_prices_async(token_addresses):
    global moralis_batch_prices_cache, moralis_batch_prices_last_fetched
    if not MORALIS_API_KEY or not token_addresses:
        return {}

    now = datetime.now(timezone.utc)
    # Check cache first
    if moralis_batch_prices_cache and (
        now - moralis_batch_prices_last_fetched
    ) < timedelta(minutes=MORALIS_BATCH_PRICE_CACHE_DURATION_MINUTES):
        # Return cached prices for the requested addresses
        return {
            addr: moralis_batch_prices_cache[addr]
            for addr in token_addresses
            if addr in moralis_batch_prices_cache
        }

    url = "https://solana-gateway.moralis.io/token/mainnet/prices"
    # Use a set to ensure unique addresses
    payload = {"addresses": list(set(token_addresses))}
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "X-API-Key": MORALIS_API_KEY,
    }
    try:
        async with asyncio.timeout(15):  # Moralis can sometimes be slow
            # Use asyncio.to_thread for synchronous requests.post call
            response = await asyncio.to_thread(
                requests.post, url, json=payload, headers=headers
            )
        response.raise_for_status()  # Raise HTTPError for bad responses (4xx or 5xx)

        # Moralis returns a list of {tokenAddress: ..., usdPrice: ...}
        api_response_list = response.json()

        # Update the cache with the new batch
        new_cache_entries = {
            item.get("tokenAddress"): item
            for item in api_response_list
            if item and item.get("tokenAddress")
        }
        moralis_batch_prices_cache.update(new_cache_entries)  # Add to existing cache
        moralis_batch_prices_last_fetched = now  # Update cache timestamp

        # Return the prices specifically for the requested addresses from the updated cache
        return {
            addr: moralis_batch_prices_cache[addr]
            for addr in token_addresses
            if addr in moralis_batch_prices_cache
        }

    except requests.exceptions.Timeout:
        print("[WARN Moralis Batch Price] Request timeout.")
    except requests.exceptions.RequestException as e:
        print(
            f"[WARN Moralis Batch Price] HTTP or other request error: {type(e).__name__} {e}"
        )
        # traceback.print_exc() # Optionally print traceback
    except json.JSONDecodeError:
        print("[ERROR Moralis Batch Price] Failed to decode JSON response.")
    except Exception as e:
        print(f"[ERROR Moralis Batch Price] Unexpected error: {type(e).__name__} {e}")
        traceback.print_exc()  # Print traceback

    # Return whatever is in the cache if the API call failed
    return {
        addr: moralis_batch_prices_cache[addr]
        for addr in token_addresses
        if addr in moralis_batch_prices_cache
    }


async def fetch_token_decimals_helius_async(token_mint):
    # print(f"DEBUG HELIUS DECIMALS: Called for {token_mint}. HELIUS_API_KEY present: {bool(HELIUS_API_KEY)}") # Too verbose
    if not HELIUS_API_KEY:
        # print(f"DEBUG HELIUS DECIMALS: No HELIUS_API_KEY for {token_mint}, returning None.") # Too verbose
        return None

    # Helius RPC endpoint for getTokenSupply
    url = f"https://rpc.helius.xyz/?api-key={HELIUS_API_KEY}"
    body = {
        "jsonrpc": "2.0",
        "id": 1,  # Use a consistent ID
        "method": "getTokenSupply",
        "params": [token_mint],
    }

    try:
        async with asyncio.timeout(10):  # Set a timeout
            # Use asyncio.to_thread for synchronous requests.post call
            response = await asyncio.to_thread(requests.post, url, json=body)

        # print(f"DEBUG HELIUS DECIMALS: Response status for {token_mint}: {response.status_code}") # Too verbose
        if response.status_code != 200:
            # Print specific error message from Helius if available
            try:
                error_data = response.json()
                print(
                    f"[WARN HELIUS DECIMALS] API returned error for {token_mint} (status {response.status_code}): {error_data.get('error', 'Unknown error')}"
                )
            except json.JSONDecodeError:
                print(
                    f"[WARN HELIUS DECIMALS] API returned error for {token_mint} (status {response.status_code}): {response.text[:200]}"
                )
            response.raise_for_status()  # This will raise HTTPError

        data = response.json()
        # print(f"DEBUG HELIUS DECIMALS: Full JSON response for {token_mint}: {data}") # Potentially very verbose

        # Navigate the nested response structure
        decs = data.get("result", {}).get("value", {}).get("decimals")

        if decs is not None:
            # print(f"DEBUG HELIUS DECIMALS: SUCCESS for {token_mint}: Decimals = {decs}") # Too verbose
            return int(decs)  # Decimals should be an integer
        else:
            # Log specific Helius error if present in the response payload
            error_detail = data.get("error", "No specific error detail in response")
            print(
                f"[WARN HELIUS DECIMALS] 'decimals' field not found in Helius response for {token_mint}. Error detail: {error_detail}"
            )
            return None

    except requests.exceptions.Timeout:
        print(f"[WARN HELIUS DECIMALS] Timeout fetching decimals for {token_mint}.")
    except requests.exceptions.RequestException as e:
        print(
            f"[WARN HELIUS DECIMALS] HTTP or other request error for {token_mint}: {type(e).__name__} - {e}"
        )
        # traceback.print_exc() # Optionally print traceback
    except json.JSONDecodeError:
        print(
            f"[ERROR HELIUS DECIMALS] Failed to decode JSON response for {token_mint}."
        )
    except Exception as e:
        print(
            f"[ERROR HELIUS DECIMALS] Unexpected Exception for {token_mint}: {type(e).__name__} - {e}"
        )
        traceback.print_exc()

    # print(f"DEBUG HELIUS DECIMALS: FAILED to get decimals for {token_mint}, returning None.") # Too verbose
    return None


async def fetch_token_metadata_moralis_async(token_mint):
    # print(f"DEBUG MORALIS META: Called for {token_mint}. MORALIS_API_KEY present: {bool(MORALIS_API_KEY)}") # Too verbose
    # Default return value in case of failure
    default_meta = {
        "decimals": None,
        "symbol": "N/A",
        "name": "N/A",
        "total_supply": None,
    }

    if not MORALIS_API_KEY:
        # print(f"DEBUG MORALIS META: No MORALIS_API_KEY for {token_mint}, returning default.") # Too verbose
        return default_meta

    url = f"https://solana-gateway.moralis.io/token/mainnet/{token_mint}/metadata"
    headers = {"X-API-Key": MORALIS_API_KEY, "Accept": "application/json"}

    try:
        async with asyncio.timeout(10):  # Set a timeout
            # Use asyncio.to_thread for synchronous requests.get call
            response = await asyncio.to_thread(requests.get, url, headers=headers)

        # print(f"DEBUG MORALIS META: Response status for {token_mint}: {response.status_code}") # Too verbose
        if response.status_code != 200:
            # Log specific Moralis error if available
            try:
                error_data = response.json()
                print(
                    f"[WARN MORALIS META] API returned error for {token_mint} (status {response.status_code}): {error_data.get('message', 'Unknown error')}"
                )
            except json.JSONDecodeError:
                print(
                    f"[WARN MORALIS META] API returned error for {token_mint} (status {response.status_code}): {response.text[:200]}"
                )
            response.raise_for_status()  # This will raise HTTPError

        data = response.json()
        # print(f"DEBUG MORALIS META: Full JSON response for {token_mint}: {data}") # Potentially verbose

        decs = int(data["decimals"]) if data.get("decimals") is not None else None
        supply_str = data.get("totalSupply")

        # Calculate total supply correctly using decimals if available
        supply = None
        if supply_str is not None and decs is not None and decs >= 0:
            try:
                supply = int(supply_str) / (10**decs)
            except (ValueError, TypeError, OverflowError):
                print(
                    f"[WARN MORALIS META] Failed to convert totalSupply or decimals for {token_mint}. Raw supply: {supply_str}, Decimals: {decs}"
                )

        symbol = data.get("symbol", "N/A")
        name = data.get("name", "N/A")

        # print(f"DEBUG MORALIS META: SUCCESS for {token_mint}: Decimals = {decs}, Symbol = {symbol}, Name = {name}, Supply = {supply}") # Too verbose

        return {
            "decimals": decs,
            "symbol": symbol,
            "name": name,
            "total_supply": supply,
        }

    except requests.exceptions.Timeout:
        print(f"[WARN MORALIS META] Timeout fetching metadata for {token_mint}.")
    except requests.exceptions.RequestException as e:
        print(
            f"[WARN MORALIS META] HTTP or other request error for {token_mint}: {type(e).__name__} - {e}"
        )
        # traceback.print_exc() # Optionally print traceback
    except json.JSONDecodeError:
        print(f"[ERROR MORALIS META] Failed to decode JSON response for {token_mint}.")
    except Exception as e:
        print(
            f"[ERROR MORALIS META] Unexpected error fetching metadata for {token_mint}: {type(e).__name__} - {e}"
        )
        traceback.print_exc()

    # print(f"DEBUG MORALIS META: FAILED to get metadata for {token_mint}, returning default.") # Too verbose
    return default_meta


async def fetch_moralis_pair_info_async(
    token_mint,
    target_exchange_name="PumpSwap",  # Or "Pump.Fun" if that's sometimes the target
    require_sol_quote=True,
    network="mainnet",  # Moralis uses 'mainnet' for Solana
):
    """
    Fetches pair information from Moralis /token/:network/:address/pairs endpoint.
    Filters by target_exchange_name and optionally SOL quote.
    Returns the most liquid pair matching the criteria, or None.
    """
    if not MORALIS_API_KEY:
        print(
            f"[WARN Moralis Pairs] MORALIS_API_KEY not set. Cannot fetch pairs for {token_mint}."
        )
        return None

    url = f"https://solana-gateway.moralis.io/token/{network}/{token_mint}/pairs"
    headers = {"X-API-Key": MORALIS_API_KEY, "Accept": "application/json"}
    params = {
        "limit": 10
    }  # Fetch a few pairs, usually the most relevant are listed first

    # print(f"DEBUG MORALIS PAIRS: Fetching URL: {url} for token: {token_mint}, Target Exchange: '{target_exchange_name}', Require SOL Quote: {require_sol_quote}")
    try:
        async with asyncio.timeout(15):  # Moralis can sometimes be a bit slower
            response = await asyncio.to_thread(
                requests.get, url, headers=headers, params=params
            )

        # print(f"DEBUG MORALIS PAIRS: Response status for {token_mint} from {url}: {response.status_code}")
        if response.status_code != 200:
            print(
                f"DEBUG MORALIS PAIRS: Error response content for {token_mint} from {url} (status {response.status_code}): {response.text[:500]}"
            )

        response.raise_for_status()
        data = response.json()

        # print(f"DEBUG MORALIS PAIRS: Full JSON response for {token_mint}: {json.dumps(data, indent=2)}") # Verbose

        api_pairs_array = data.get("pairs")

        if (
            api_pairs_array
            and isinstance(api_pairs_array, list)
            and len(api_pairs_array) > 0
        ):
            # print(f"DEBUG MORALIS PAIRS: Found {len(api_pairs_array)} pairs in raw API response for {token_mint} from {url}.")
            valid_pairs = []
            for p_idx, p_data in enumerate(api_pairs_array):
                # p_addr = p_data.get('pairAddress', 'N/A_ADDR')
                # p_exchange_name = p_data.get('exchangeName', 'N/A_EXCHANGE')
                # p_base_token = p_data.get('baseToken', 'N/A_BASE') # Moralis directly gives baseToken and quoteToken mints
                # p_quote_token = p_data.get('quoteToken', 'N/A_QUOTE')

                exchange_match = p_data.get("exchangeName") == target_exchange_name

                sol_quote_match = True
                if require_sol_quote:
                    sol_quote_match = p_data.get("quoteToken") == SOL_MINT_ADDRESS

                # Ensure our token_mint is the baseToken in the pair from Moralis
                base_token_match = p_data.get("baseToken") == token_mint

                if exchange_match and sol_quote_match and base_token_match:
                    # print(f"DEBUG MORALIS PAIRS: Pair {p_data.get('pairAddress')} QUALIFIED. Liquidity: ${p_data.get('liquidityUsd', 0):,.0f}")
                    valid_pairs.append(p_data)  # Add the whole pair data object

            if not valid_pairs:
                # print(f"DEBUG MORALIS PAIRS: No pairs matched ALL criteria for {token_mint} after checking {len(api_pairs_array)} pairs from {url}.")
                return None

            valid_pairs.sort(
                key=lambda p_item: p_item.get("liquidityUsd", 0), reverse=True
            )
            selected_pair_data = valid_pairs[0]  # This is now a Moralis pair object

            # We need to transform this Moralis pair object into the structure
            # that the rest of the code (previously expecting DexScreener format) uses.
            # Key fields needed by the rest of the script:
            # pairAddress, baseToken.address, quoteToken.address, priceUsd, volume.h24 (or m5), liquidity.usd
            # DexScreener also had txns, priceChange, pairCreatedAt. These might be missing/different from Moralis.

            transformed_pair = {
                "pairAddress": selected_pair_data.get("pairAddress"),
                "baseToken": {
                    "address": selected_pair_data.get("baseToken")
                },  # Construct nested structure
                "quoteToken": {
                    "address": selected_pair_data.get("quoteToken")
                },  # Construct nested structure
                "priceUsd": (
                    str(selected_pair_data.get("usdPrice"))
                    if selected_pair_data.get("usdPrice") is not None
                    else None
                ),  # Ensure string like DexScreener
                "dexId": selected_pair_data.get(
                    "exchangeName"
                ),  # Using exchangeName as dexId
                "liquidity": {"usd": selected_pair_data.get("liquidityUsd")},
                # Volume: Moralis gives 'volume24hrUsd'. DexScreener has 'volume.h24', 'volume.m5' etc.
                # We need to map this appropriately or accept that only 24hr volume might be available from this source.
                "volume": {
                    "h24": selected_pair_data.get("volume24hrUsd"),
                    "m5": None,  # Moralis /pairs doesn't directly provide m5 volume here. We'd need another call or use h24 as proxy.
                    # Or, if you get m5 volume from another Moralis endpoint, integrate it here.
                },
                # Txns: Moralis /pairs endpoint does not provide detailed txns (buys/sells per interval) like DexScreener.
                "txns": {
                    "m5": {"buys": None, "sells": None},
                    "h1": {"buys": None, "sells": None},
                },  # Placeholder
                # PriceChange: Moralis /pairs has 'usdPrice24hrChangePercent'. DexScreener has m5, h1 etc.
                "priceChange": {
                    "h24": selected_pair_data.get("usdPrice24hrChange"),
                    "m5": None,
                },  # Placeholder
                # pairCreatedAt: Not directly available in this Moralis response object.
                "pairCreatedAt": None,  # Set to None, as it's not in the provided Moralis structure.
                # This will impact age calculations.
            }
            # print(f"DEBUG MORALIS PAIRS: Transformed selected pair for {token_mint}: {transformed_pair.get('pairAddress')}")
            return transformed_pair
        else:
            # print(f"DEBUG MORALIS PAIRS: No 'pairs' array or empty for {token_mint} in API response from {url}.")
            return None

    except requests.exceptions.Timeout:
        print(
            f"[WARN Moralis Pairs] Timeout fetching pair info for {token_mint} from {url}"
        )
    except requests.exceptions.HTTPError as e_http:
        print(
            f"[WARN Moralis Pairs] HTTPError for {token_mint} from {url}: {e_http}. Response: {e_http.response.text[:200] if e_http.response else 'N/A'}"
        )
    except requests.exceptions.RequestException as e:
        print(f"[WARN Moralis Pairs] RequestException for {token_mint} from {url}: {e}")
    except json.JSONDecodeError as e_json:
        print(
            f"[ERROR Moralis Pairs] JSONDecodeError for {token_mint} from {url}. Response text: {response.text[:500] if 'response' in locals() and hasattr(response, 'text') else 'Response object not available or no text'}. Error: {e_json}"
        )
    except Exception as e:
        print(
            f"[ERROR Moralis Pairs] Unexpected error fetching pair info for {token_mint} from {url}: {type(e).__name__} - {e}"
        )
        traceback.print_exc()
    return None


async def fetch_dexscreener_pair_info_async(
    token_mint_or_pair_address,
    is_pair_address=False,
    target_dex_id_for_discovery="pumpswap",
    require_sol_quote_for_discovery=True,
):
    if is_pair_address:
        url = f"https://api.dexscreener.com/latest/dex/pairs/solana/{token_mint_or_pair_address}"
    else:
        url = f"https://api.dexscreener.com/token-pairs/v1/solana/{token_mint_or_pair_address}"  # Discovery endpoint

    # print(f"DEBUG DSCR: Fetching URL: {url} for '{token_mint_or_pair_address}' (is_pair_address: {is_pair_address})")
    try:
        async with asyncio.timeout(10):
            response = await asyncio.to_thread(requests.get, url, timeout=7)

        # print(f"DEBUG DSCR: Response status for '{token_mint_or_pair_address}': {response.status_code}")
        if response.status_code != 200:
            if not (
                is_pair_address and response.status_code == 404
            ):  # Allow 404 for specific pair lookup
                print(
                    f"DEBUG DSCR: HTTP Error for '{token_mint_or_pair_address}' (status {response.status_code}): {response.text[:200]}"
                )
            response.raise_for_status()

        data = response.json()
        # print(f"DEBUG DSCR: Raw JSON for '{token_mint_or_pair_address}': {json.dumps(data, indent=2)}")

        pairs_to_process = []
        if is_pair_address:  # Expecting data for a single pair
            if isinstance(data, dict) and data.get("pair"):
                pairs_to_process = [
                    data["pair"]
                ]  # Dexscreener /latest/dex/pairs returns {"pair": {...}}
            elif (
                isinstance(data, dict)
                and data.get("pairs")
                and isinstance(data.get("pairs"), list)
                and len(data.get("pairs")) > 0
            ):  # Check if it's {"pairs": [{...}]}
                pairs_to_process = [
                    data.get("pairs")[0]
                ]  # Take the first if it's an array for some reason
            else:
                # print(f"DEBUG DSCR: No 'pair' or 'pairs' key found in specific pair response for {token_mint_or_pair_address}. Data: {str(data)[:200]}")
                return None
        else:  # Discovery mode (URL was /token-pairs/v1/...)
            if isinstance(data, list):  # This endpoint returns a direct list
                pairs_array = data
            else:
                # print(f"DEBUG DSCR: Unexpected response for token discovery {token_mint_or_pair_address}. Expected list. Got: {type(data)}")
                return None

            if pairs_array:  # pairs_array is now guaranteed to be a list if not None
                for p_data in pairs_array:
                    dex_id_match = p_data.get("dexId") == target_dex_id_for_discovery
                    sol_quote_match = (
                        True
                        if not require_sol_quote_for_discovery
                        else (
                            p_data.get("quoteToken", {}).get("address")
                            == SOL_MINT_ADDRESS
                        )
                    )
                    base_token_match = (
                        p_data.get("baseToken", {}).get("address")
                        == token_mint_or_pair_address
                    )
                    if dex_id_match and sol_quote_match and base_token_match:
                        pairs_to_process.append(p_data)

        if not pairs_to_process:
            # print(f"DEBUG DSCR: No suitable pairs found/processed for '{token_mint_or_pair_address}'.")
            return None

        if len(pairs_to_process) > 1 and not is_pair_address:
            pairs_to_process.sort(
                key=lambda p_item: p_item.get("liquidity", {}).get("usd", 0),
                reverse=True,
            )

        selected_pair_data = pairs_to_process[0]
        # print(f"DEBUG DSCR: Selected pair for '{token_mint_or_pair_address}': {selected_pair_data.get('pairAddress')} DEX: {selected_pair_data.get('dexId')}")
        return selected_pair_data

    except requests.exceptions.HTTPError as e_http:
        if e_http.response.status_code == 404:  # Not found is a common case
            # print(f"DEBUG DSCR: Resource '{token_mint_or_pair_address}' not found on DexScreener (404) via URL {url}.")
            pass  # Return None will happen
        else:
            print(
                f"[WARN DexScreener] HTTPError for '{token_mint_or_pair_address}' from {url}: {e_http}. Response: {e_http.response.text[:200] if e_http.response else 'N/A'}"
            )
    except requests.exceptions.Timeout:
        print(
            f"[WARN DexScreener] Timeout fetching pair info for '{token_mint_or_pair_address}' from {url}"
        )
    except requests.exceptions.RequestException as e:
        print(
            f"[WARN DexScreener] RequestException for '{token_mint_or_pair_address}' from {url}: {e}"
        )
    except json.JSONDecodeError as e_json:
        print(
            f"[ERROR DexScreener] JSONDecodeError for '{token_mint_or_pair_address}' from {url}. Response text: {response.text[:500] if 'response' in locals() and hasattr(response, 'text') else 'Response object not available or no text'}. Error: {e_json}"
        )
    except Exception as e:
        print(
            f"[ERROR DexScreener] Unexpected error fetching pair info for '{token_mint_or_pair_address}' from {url}: {type(e).__name__} - {e}"
        )
        traceback.print_exc()
    return None


async def fetch_token_accounts_by_owner_helius_async(
    owner_address, program_id="TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"
):
    if not HELIUS_API_KEY:
        return []
    url = f"https://rpc.helius.xyz/?api-key={HELIUS_API_KEY}"
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "getTokenAccountsByOwner",
        "params": [
            owner_address,
            {"programId": program_id},
            {"encoding": "jsonParsed"},
        ],
    }
    try:
        async with asyncio.timeout(10):
            response = await asyncio.to_thread(requests.post, url, json=body)
        response.raise_for_status()
        return response.json().get("result", {}).get("value", [])
    except:
        return []


async def fetch_historical_ohlcv_moralis_async(
    pair_address, from_ts_ms, to_ts_ms, timeframe="5m", limit=100
):
    if not MORALIS_API_KEY or not all([pair_address, from_ts_ms, to_ts_ms]):
        return []
    from_s, to_s = int(from_ts_ms / 1000), int(to_ts_ms / 1000)
    if (to_s - from_s) < {"1m": 60, "5m": 300, "15m": 900, "1h": 3600}.get(
        timeframe, 60
    ):
        return []
    url = f"https://solana-gateway.moralis.io/token/mainnet/pairs/{pair_address}/ohlcv"
    params = {
        "timeframe": timeframe,
        "currency": "usd",
        "fromDate": str(from_s),
        "toDate": str(to_s),
        "limit": str(limit),
    }
    headers = {"X-API-Key": MORALIS_API_KEY, "Accept": "application/json"}
    try:
        async with asyncio.timeout(15):
            response = await asyncio.to_thread(
                requests.get, url, headers=headers, params=params
            )
        response.raise_for_status()
        return response.json().get("result", [])
    except:
        return []


async def fetch_all_token_holders_helius(token_mint_address):
    if not HELIUS_API_KEY:
        return []
    page, limit, all_accs = 1, 1000, []
    while True:
        try:
            req = {
                "jsonrpc": "2.0",
                "id": f"gh-{page}",
                "method": "getTokenAccounts",
                "params": {"page": page, "limit": limit, "mint": token_mint_address},
            }
            async with asyncio.timeout(20):
                response = await asyncio.to_thread(
                    requests.post,
                    f"https://mainnet.helius-rpc.com/?api-key={HELIUS_API_KEY}",
                    headers={"Content-Type": "application/json"},
                    json=req,
                )
            response.raise_for_status()
            data = response.json()
            if "error" in data:
                break
            batch = data.get("result", {}).get("token_accounts", [])
            if not batch:
                break
            all_accs.extend(batch)
            if len(batch) < limit:
                break
            page += 1
            await asyncio.sleep(0.2)
        except:
            break
    return all_accs


def decode_spl_balance(base64_data):
    try:
        return struct.unpack_from("<Q", base64.b64decode(base64_data), 64)[0]
    except:
        return 0


def calculate_top_n_holders_summary(
    accounts,
    token_decs_int,
    lp_pair_addr=None,
    n_vals=(10, 20),
    max_csv_h=MAX_TOP_HOLDERS_IN_CSV,
):
    res = {}
    console_top_key = f"console_top_{max(n_vals)}_holders_excl_lp"
    if not isinstance(token_decs_int, int) or token_decs_int < 0:
        for n_val in n_vals:
            res[f"percent_held_by_top_{n_val}_excl_lp"] = None
        for i_csv in range(1, max_csv_h + 1):
            res[f"Holder_{i_csv}_Pct_Excl_LP"] = None
        res[console_top_key] = []
        return res
    owner_bals, total_supply_raw_calc = defaultdict(int), 0
    if not accounts:
        for n_val in n_vals:
            res[f"percent_held_by_top_{n_val}_excl_lp"] = 0.0
        for i_csv in range(1, max_csv_h + 1):
            res[f"Holder_{i_csv}_Pct_Excl_LP"] = None
        res[console_top_key] = []
        return res
    for acc_item in accounts:
        owner_addr, amount_str_val = acc_item.get("owner"), acc_item.get("amount")
        if owner_addr and amount_str_val:
            if lp_pair_addr and owner_addr == lp_pair_addr:
                continue
            try:
                amount_int_val = int(amount_str_val)
                owner_bals[owner_addr] += amount_int_val
                total_supply_raw_calc += amount_int_val
            except ValueError:
                continue
    if total_supply_raw_calc == 0:
        for n_val in n_vals:
            res[f"percent_held_by_top_{n_val}_excl_lp"] = 0.0
        for i_csv in range(1, max_csv_h + 1):
            res[f"Holder_{i_csv}_Pct_Excl_LP"] = None
        res[console_top_key] = []
        return res
    sorted_owners_list = sorted(
        owner_bals.items(), key=lambda x_item: x_item[1], reverse=True
    )
    res[console_top_key] = [
        {"owner": o_addr, "percentage": round((b_val / total_supply_raw_calc) * 100, 4)}
        for o_addr, b_val in sorted_owners_list[: max(n_vals)]
    ]
    for n_val in n_vals:
        top_n_sum_val = sum(b_val for _, b_val in sorted_owners_list[:n_val])
        res[f"percent_held_by_top_{n_val}_excl_lp"] = round(
            (top_n_sum_val / total_supply_raw_calc) * 100, 2
        )
    for i_csv in range(max_csv_h):
        res[f"Holder_{i_csv+1}_Pct_Excl_LP"] = (
            round((sorted_owners_list[i_csv][1] / total_supply_raw_calc) * 100, 2)
            if i_csv < len(sorted_owners_list)
            else None
        )
    return res


async def handle_ws_balance_update(token_mint, account_type, raw_balance):
    if token_mint not in tracked_tokens:
        return
    tk_d = tracked_tokens[token_mint]
    if account_type == "base":
        tk_d["ws_base_balance_raw"] = raw_balance
    elif account_type == "quote":
        tk_d["ws_quote_balance_raw"] = raw_balance
    else:
        return
    base_raw = tk_d.get("ws_base_balance_raw")
    quote_raw = tk_d.get("ws_quote_balance_raw")
    if base_raw is None or quote_raw is None:
        return
    pair_info = tk_d.get("pair_info", {})
    base_decs = pair_info.get("base_decimals")
    quote_decs = pair_info.get("quote_decimals")
    quote_mint_addr = pair_info.get("quote_mint")
    if base_decs is None or quote_decs is None or quote_mint_addr is None:
        tk_d["current_usd_price_from_ws"] = None
        if not tk_d.get("ws_setup_failed_reason"):
            print(
                f"[WARN WS UPDATE] Missing pair info for price calc for {token_mint[:6]}.."
            )
            tk_d["ws_setup_failed_reason"] = "Missing pair info for WS price calc"
        return
    if base_raw <= 0 or quote_raw <= 0:
        tk_d["current_usd_price_from_ws"] = 0.0
        tk_d["current_price_from_ws_in_quote_units"] = 0.0
        return

    try:
        base_decs = int(base_decs)
        quote_decs = int(quote_decs)
        adj_base = base_raw / (10**base_decs)
        adj_quote = quote_raw / (10**quote_decs)

        if adj_base <= 1e-18:
            tk_d["current_usd_price_from_ws"] = None
            tk_d["current_price_from_ws_in_quote_units"] = None
            return

        price_in_quote = adj_quote / adj_base
        tk_d["current_price_from_ws_in_quote_units"] = price_in_quote

        usd_p = None
        if quote_mint_addr == SOL_MINT_ADDRESS:
            if current_sol_usd_price is not None and current_sol_usd_price > 0:
                usd_p = price_in_quote * current_sol_usd_price
        elif quote_mint_addr in [USDC_MINT_ADDRESS, USDT_MINT_ADDRESS]:
            usd_p = price_in_quote
        # No else needed, usd_p remains None for other quote tokens

        if usd_p is not None and not np.isnan(usd_p) and usd_p >= 0:
            now = datetime.now(timezone.utc)
            tk_d["current_usd_price_from_ws"] = float(usd_p)

            tk_d.setdefault("price_history_ws_usd", []).append((now, float(usd_p)))
            cutoff_time = now - timedelta(hours=1, minutes=10)
            tk_d["price_history_ws_usd"] = [
                p for p in tk_d.get("price_history_ws_usd", []) if p[0] >= cutoff_time
            ]

            current_ath = tk_d.get("ath_price")
            current_atl = tk_d.get("atl_price")

            if current_ath is None or usd_p > current_ath:
                tk_d["ath_price"], tk_d["ath_timestamp"] = float(usd_p), now
            if current_atl is None or usd_p < current_atl:
                tk_d["atl_price"], tk_d["atl_timestamp"] = float(usd_p), now

            supply = tk_d.get("total_supply")
            if supply is not None and supply > 0:
                mcap = usd_p * supply
                if mcap >= 1e5 and tk_d.get("time_to_100k_mcap_seconds") is None:
                    tk_d["time_to_100k_mcap_seconds"] = round(
                        (now - tk_d["start_time"]).total_seconds()
                    )
                if mcap >= 1e6 and tk_d.get("time_to_1m_mcap_seconds") is None:
                    tk_d["time_to_1m_mcap_seconds"] = round(
                        (now - tk_d["start_time"]).total_seconds()
                    )
        else:
            tk_d["current_usd_price_from_ws"] = None

    except Exception as e_ws_calc:
        print(
            f"[ERROR WS UPDATE] Calculation error for {token_mint[:6]}..: {e_ws_calc}"
        )
        traceback.print_exc()
        tk_d["current_usd_price_from_ws"] = None
        tk_d["current_price_from_ws_in_quote_units"] = None


async def subscribe_to_lp_account_helius(account_pubkey, token_mint, account_type):
    if not HELIUS_WS_URI:
        if token_mint in tracked_tokens:
            tracked_tokens[token_mint]["ws_failed"] = True
            tracked_tokens[token_mint][
                "ws_setup_failed_reason"
            ] = "HELIUS_API_KEY missing for WS"
        print(
            f"[WARN WS SUBSCRIBE] Helius WS URI not set. Cannot subscribe for {token_mint[:6]}.. ({account_type})."
        )
        return

    retries, max_r, initial_delay = 0, 10, 2  # Max 10 retries, starting with 2s delay
    max_delay = 60  # Cap max retry delay

    while retries < max_r:
        delay = min(
            initial_delay * (2**retries), max_delay
        )  # Exponential backoff capped

        try:
            # --- MODIFICATION HERE ---
            async with websockets.connect(
                HELIUS_WS_URI,
                open_timeout=20,  # For connection attempt
                # You might also consider ping_interval and ping_timeout for keeping connection alive
                # ping_interval=20,
                # ping_timeout=20
            ) as ws:
                # --- END MODIFICATION ---
                await ws.send(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 1
                            + (retries * 1000)
                            + (1 if account_type == "base" else 2),  # Unique ID
                            "method": "accountSubscribe",
                            "params": [
                                account_pubkey,
                                {"encoding": "base64", "commitment": "confirmed"},
                            ],
                        }
                    )
                )

                try:
                    subscribe_response = await asyncio.wait_for(
                        ws.recv(), timeout=10
                    )  # Timeout for receiving subscription confirmation
                    sub_data = json.loads(subscribe_response)
                    if sub_data.get("result") is None or sub_data.get("id") != (
                        1 + (retries * 1000) + (1 if account_type == "base" else 2)
                    ):
                        print(
                            f"[WARN WS SUBSCRIBE] Did not receive expected subscription confirmation for {account_pubkey[:6]}.. ({account_type}). Response: {sub_data}"
                        )
                except asyncio.TimeoutError:
                    print(
                        f"[WARN WS SUBSCRIBE] Timeout waiting for subscription confirmation for {account_pubkey[:6]}.. ({account_type})."
                    )
                except Exception as e_sub_confirm:
                    print(
                        f"[ERROR WS SUBSCRIBE] Error processing subscription confirmation for {account_pubkey[:6]}.. ({account_type}): {e_sub_confirm}. Continuing."
                    )

                async for msg_raw in ws:
                    try:
                        msg_j = json.loads(msg_raw)
                        if (
                            msg_j.get("method") == "accountNotification"
                            and isinstance(msg_j.get("params"), dict)
                            and isinstance(msg_j["params"].get("result"), dict)
                            and isinstance(msg_j["params"]["result"].get("value"), dict)
                            and isinstance(
                                msg_j["params"]["result"]["value"].get("data"), list
                            )
                            and len(msg_j["params"]["result"]["value"]["data"]) > 0
                            and isinstance(
                                msg_j["params"]["result"]["value"]["data"][0], str
                            )
                        ):
                            await handle_ws_balance_update(
                                token_mint,
                                account_type,
                                decode_spl_balance(
                                    msg_j["params"]["result"]["value"]["data"][0]
                                ),
                            )
                    except json.JSONDecodeError:
                        print(
                            f"[ERROR WS SUBSCRIBE] Failed to decode JSON message from WS for {account_pubkey[:6]}.. ({account_type})."
                        )
                    except Exception as e_ws_msg:
                        print(
                            f"[ERROR WS SUBSCRIBE] Error processing WS message for {account_pubkey[:6]}.. ({account_type}): {e_ws_msg}"
                        )
                        traceback.print_exc()

        except (
            websockets.exceptions.ConnectionClosedError,
            websockets.exceptions.ConnectionClosedOK,
            ConnectionRefusedError,
            asyncio.TimeoutError,  # This can be raised by websockets.connect itself if open_timeout expires
            OSError,
        ) as e_ws_conn:
            print(
                f"[WARN WS SUBSCRIBE] Connection error/closed for {token_mint[:6]}.. ({account_type}, {account_pubkey[:6]}..). Type: {type(e_ws_conn).__name__}. Retrying in {delay:.1f}s..."
            )
            retries += 1
            if token_mint in tracked_tokens:
                tracked_tokens[token_mint][
                    "ws_setup_failed_reason"
                ] = f"WS conn error ({type(e_ws_conn).__name__})"
        except (
            Exception
        ) as e_ws_outer:  # Catch any other unexpected exceptions including the TypeError
            print(
                f"[ERROR WS SUBSCRIBE] Outer loop unexpected error for {token_mint[:6]}.. ({account_type}, {account_pubkey[:6]}..): {type(e_ws_outer).__name__} - {e_ws_outer}. Retrying in {delay:.1f}s..."
            )
            traceback.print_exc()
            retries += 1
            if token_mint in tracked_tokens:
                tracked_tokens[token_mint][
                    "ws_setup_failed_reason"
                ] = f"WS unexpected error ({type(e_ws_outer).__name__})"

        if token_mint not in tracked_tokens or not tracked_tokens[token_mint].get(
            "is_active", True
        ):
            break

        if retries >= max_r:
            if token_mint in tracked_tokens:
                tracked_tokens[token_mint]["ws_failed"] = True
                tracked_tokens[token_mint][
                    "ws_setup_failed_reason"
                ] = f"Max WS retries ({max_r}) reached for {account_type}"
                print(
                    f"[ERROR WS SUBSCRIBE] Max retries ({max_r}) reached for {token_mint[:6]}.. ({account_type}, {account_pubkey[:6]}..). WS failed for this token."
                )
            break

        await asyncio.sleep(delay)


# Removed get_net_token_bought_amount_placeholder as it's for insider filtering/sim


# --- Modified cleanup function ---
async def _cleanup_and_remove_token(token_mint, reason_str):
    """
    Cleans up resources for a token when tracking stops.
    Saves pending CSV snapshots, logs to processed_tokens_log.txt, and cancels WS tasks.
    Removes token from tracked_tokens.
    """
    global tracked_tokens

    token_data = tracked_tokens.get(token_mint)
    if not token_data or not token_data.get("is_active", True):
        return

    # Get symbol and LP address before potentially deleting token_data parts
    symbol = token_data.get("symbol", "N/A")
    lp_address_for_log = token_data.get("lp_address")  # Get the LP address for logging

    print(
        f"{Fore.YELLOW}⏰ Removing token {token_mint[:6]} ({symbol}) from tracking. Reason: {reason_str}{Style.RESET_ALL}"
    )

    message_to_send = {
        "type": "remove_token",
        "token_mint": token_mint,
        "reason": reason_str,
        "end_time_utc": datetime.now(timezone.utc).isoformat(),
    }
    await broadcast_message(message_to_send)

    snapshots = token_data.get("csv_snapshots", [])
    if snapshots:
        for snap_row in snapshots:
            if (
                "tracking_end_utc" not in snap_row
                or snap_row["tracking_end_utc"] is None
            ):
                snap_row["tracking_end_utc"] = datetime.now(timezone.utc).isoformat()
            append_to_csv(snap_row)
        token_data["csv_snapshots"] = []

    # ---- ADD THIS: Log to processed_tokens_log.txt ----
    # Log only if the reason for removal is duration ended (or other "successful completion" reasons)
    # You might want to adjust this condition based on when you consider a token "fully processed".
    # For now, let's assume any removal after being active means it was processed enough to log.
    # And ensure we have the LP address.
    if lp_address_for_log:
        try:
            with open(PROCESSED_TOKENS_LOG_FILE, "a", encoding="utf-8") as f_log:
                f_log.write(f"{token_mint},{lp_address_for_log}\n")
            # print(f"[INFO] Logged {token_mint[:6]},{lp_address_for_log[:6]} to {PROCESSED_TOKENS_LOG_FILE} after removal reason: {reason_str}")
        except Exception as e_log:
            print(
                f"[ERROR] Failed to log {token_mint} to {PROCESSED_TOKENS_LOG_FILE}: {e_log}"
            )
            traceback.print_exc()
    else:
        print(
            f"[WARN] Could not log {token_mint[:6]} to processed log: LP address was missing in token_data."
        )
    # ---- END OF ADDITION ----

    ws_tasks_to_cancel = token_data.get("ws_tasks", [])
    if ws_tasks_to_cancel:
        for ws_task in ws_tasks_to_cancel:
            if ws_task and not ws_task.done():
                ws_task.cancel()
        try:
            await asyncio.gather(
                *[
                    asyncio.wait_for(task, timeout=0.2)
                    for task in ws_tasks_to_cancel
                    if task and not task.done()
                ],
                return_exceptions=True,
            )
        except (asyncio.TimeoutError, asyncio.CancelledError):
            pass
        except Exception as e_ws_cancel_wait:
            print(
                f"   -> CLEANUP: Error during WS tasks cancellation wait for {token_mint[:6]}: {e_ws_cancel_wait}"
            )
            traceback.print_exc()

    if token_mint in tracked_tokens:
        del tracked_tokens[token_mint]


# --- Modified function to accept and store the provided LP address ---
async def initialize_dynamic_token(tk_mint, lp_address):
    """
    Initializes tracking for a new token mint using a provided LP address.
    Fetches metadata, stores the LP address, and prepares for WS subscription.
    Skips pair discovery APIs. Broadcasts new token event.
    """
    global tracked_tokens  # Ensure global access for modification
    now_init = datetime.now(timezone.utc)  # Define now_init here

    # Check if token is already tracked (redundant check, but safe)
    if tk_mint in tracked_tokens:
        # print(f"DEBUG INIT: Token {tk_mint[:6]}.. already being tracked.") # Too verbose
        return False  # Already tracking

    # Validate the provided LP address format again as a safeguard
    # A basic check is good, but more robust validation might be needed depending on source
    if not (
        isinstance(lp_address, str)
        and 32 <= len(lp_address) <= 44
        and lp_address.isalnum()
        and not lp_address.isdigit()
    ):
        print(
            f"{Fore.RED}FATAL INIT [{tk_mint[:6]}]: Provided invalid LP address format: {lp_address}. Cannot initialize.{Style.RESET_ALL}"
        )
        return False

    print(
        f"🆕 Initializing DYNAMIC token: {tk_mint} with PROVIDED LP address: {lp_address}..."
    )
    # now_init = datetime.now(timezone.utc) # Moved up

    # Step 1: Fetch Metadata (Decimals, Symbol, Name, Supply) for the TOKEN MINT
    # This part remains the same as it's about the token itself, not the pair.
    meta = await fetch_token_metadata_moralis_async(tk_mint)

    # Fallback for decimals if Moralis fails
    if meta.get("decimals") is None:
        print(
            f"  {Fore.YELLOW}WARN INIT [{tk_mint[:6]}]: Moralis failed to provide decimals. Trying Helius...{Style.RESET_ALL}"
        )
        # Fetch decimals for the token mint using Helius
        helius_decs = await fetch_token_decimals_helius_async(tk_mint)
        if helius_decs is not None:
            meta["decimals"] = helius_decs
            print(
                f"  {Fore.GREEN}INFO INIT [{tk_mint[:6]}]: Successfully got decimals from Helius: {helius_decs}{Style.RESET_ALL}"
            )
        else:
            # Critical failure if decimals cannot be determined. Assume 6 as last resort.
            default_decs = 6  # Common default for Pump.fun tokens
            meta["decimals"] = default_decs
            meta["decimals_assumed"] = True  # Flag that we guessed
            print(
                f"  {Fore.RED}FATAL INIT [{tk_mint[:6]}]: Moralis & Helius failed for decimals. Assuming {default_decs}. This token may not track correctly.{Style.RESET_ALL}"
            )
            # If decimals are None, many calculations will fail. Mark as inactive if decimals are None after attempts
            if meta.get("decimals") is None:
                token_struct = {  # Initialize with minimal data if critical info missing
                    "start_time": now_init,
                    "symbol": meta.get("symbol", "N/A"),
                    "name": meta.get("name", "N/A"),
                    "total_supply": None,
                    "total_supply_decimals": None,  # Explicitly None
                    "decimals_assumed": False,
                    "ws_tasks": [],
                    "is_active": False,  # Mark as inactive because decimals are missing
                    "lp_address": lp_address,
                    "ws_setup_pending": False,  # No point trying WS without decimals
                    "ws_setup_failed_reason": "Critical: Decimals not found.",
                    "ws_failed": True,
                    "pair_info_raw_dexs": None,
                    "pair_info": None,
                    "time_to_100k_mcap_seconds": None,
                    "time_to_1m_mcap_seconds": None,
                    "price_history_ws_usd": [],
                    "current_usd_price_from_ws": None,
                    "current_price_from_ws_in_quote_units": None,
                    "ws_base_balance_raw": None,
                    "ws_quote_balance_raw": None,
                    "pair_created_at_timestamp_ms": None,
                    "approx_time_to_graduate_seconds": None,
                    "price_at_detection_usd": None,
                    "pre_detection_ath_usd": None,
                    "pre_detection_atl_usd": None,
                    "pre_detection_volume_usd": None,
                    "pre_detection_candles_count": None,
                    "ath_price": None,
                    "ath_timestamp": None,
                    "atl_price": None,
                    "atl_timestamp": None,
                    "csv_snapshots": [],
                    "last_moralis_analytics_data": {},
                    "moralis_analytics_last_fetched": datetime.min.replace(
                        tzinfo=timezone.utc
                    ),
                    "last_moralis_holders_data": {},
                    "moralis_holders_last_fetched": datetime.min.replace(
                        tzinfo=timezone.utc
                    ),
                    "top_holders_data": {},
                    "top_holders_last_fetched": datetime.min.replace(
                        tzinfo=timezone.utc
                    ),
                    "pair_metrics_last_fetched": datetime.min.replace(
                        tzinfo=timezone.utc
                    ),
                    "last_ws_setup_attempt_ts": datetime.min.replace(
                        tzinfo=timezone.utc
                    ),
                }
                tracked_tokens[tk_mint] = token_struct
                print(
                    f"[INFO DYNAMIC] Initialized DYNAMIC token {tk_mint[:6]}.. ({token_struct.get('symbol', 'N/A')}) but MARKED INACTIVE due to missing decimals."
                )
                # Broadcast even if inactive, so listener knows about the attempt and failure reason
                message_to_send_inactive = {
                    "type": "new_token",
                    "token_mint": tk_mint,
                    "lp_address": lp_address,
                    "symbol": token_struct.get("symbol", "N/A"),
                    "name": token_struct.get("name", "N/A"),
                    "start_time_utc": now_init.isoformat(),
                    "status": "inactive",  # Indicate it's inactive
                    "reason": "Critical: Decimals not found.",
                }
                await broadcast_message(message_to_send_inactive)
                return False  # Initialization failed critically

    # Initialize the token data structure
    token_struct = {
        "start_time": now_init,  # When we started tracking this token
        "symbol": meta.get("symbol", "N/A"),
        "name": meta.get("name", "N/A"),
        "total_supply": meta.get(
            "total_supply"
        ),  # Total supply adjusted for decimals if available
        "total_supply_decimals": meta.get("decimals"),  # Integer decimals
        "decimals_assumed": meta.get(
            "decimals_assumed", False
        ),  # Flag if decimals were assumed
        "ws_tasks": [],  # List to hold WebSocket task objects for LP balances
        "is_active": True,  # Flag to indicate if token is still being tracked
        "lp_address": lp_address,
        "pair_info_raw_dexs": None,
        "pair_info": None,
        "time_to_100k_mcap_seconds": None,
        "time_to_1m_mcap_seconds": None,
        "ws_setup_pending": True,
        "ws_setup_failed_reason": None,
        "ws_failed": False,
        "price_history_ws_usd": [],
        "current_usd_price_from_ws": None,
        "current_price_from_ws_in_quote_units": None,
        "ws_base_balance_raw": None,
        "ws_quote_balance_raw": None,
        "pair_created_at_timestamp_ms": None,
        "approx_time_to_graduate_seconds": None,
        "price_at_detection_usd": None,
        "pre_detection_ath_usd": None,
        "pre_detection_atl_usd": None,
        "pre_detection_volume_usd": None,
        "pre_detection_candles_count": None,
        "ath_price": None,
        "ath_timestamp": None,
        "atl_price": None,
        "atl_timestamp": None,
        "csv_snapshots": [],
        "last_moralis_analytics_data": {},
        "moralis_analytics_last_fetched": datetime.min.replace(tzinfo=timezone.utc),
        "last_moralis_holders_data": {},
        "moralis_holders_last_fetched": datetime.min.replace(tzinfo=timezone.utc),
        "top_holders_data": {},
        "top_holders_last_fetched": datetime.min.replace(tzinfo=timezone.utc),
        "pair_metrics_last_fetched": datetime.min.replace(tzinfo=timezone.utc),
        "last_ws_setup_attempt_ts": datetime.min.replace(tzinfo=timezone.utc),
    }

    tracked_tokens[tk_mint] = token_struct

    init_status_msg = f"[INFO DYNAMIC] Initialized DYNAMIC token {tk_mint[:6]}.. ({token_struct.get('symbol', 'N/A')})"
    init_status_msg += f" with PROVIDED LP pair: {lp_address[:6]}..."
    init_status_msg += f" Decimals: {token_struct.get('total_supply_decimals', 'N/A')}{' (Assumed)' if token_struct.get('decimals_assumed') else ''}."
    init_status_msg += f" WS setup: Pending."
    print(init_status_msg)

    # ---- ADD THIS AFTER token is successfully added to tracked_tokens and init_status_msg is printed ----
    if token_struct.get(
        "is_active", True
    ):  # Only broadcast if initialization was successful and active
        message_to_send = {
            "type": "new_token",
            "token_mint": tk_mint,
            "lp_address": lp_address,
            "symbol": token_struct.get("symbol", "N/A"),
            "name": token_struct.get("name", "N/A"),
            "start_time_utc": now_init.isoformat(),  # now_init is defined at the start of this function
        }
        await broadcast_message(message_to_send)
    # ---- END OF ADDITION ----

    return token_struct.get("is_active", True)


# --- Modified function to use the stored LP address for WS setup and initial metrics/history ---
async def try_complete_ws_setup(tk_mint, tk_d):
    """
    Attempts to complete the WebSocket setup for a token using the stored LP address.
    Fetches LP token account public keys via Helius.
    Also fetches initial pair metrics (like pairCreatedAt) and pre-detection history
    for the provided LP address if not already done.
    """
    # Check if WS setup is already pending or if tasks are already running
    if not tk_d.get("ws_setup_pending", False) or tk_d.get("ws_tasks"):
        # print(f"DEBUG WS_SETUP [{tk_mint[:6]}]: WS setup not pending or tasks already exist. Skipping setup attempt.") # Too verbose
        return False  # WS setup not needed or already done

    now_ws_setup = datetime.now(timezone.utc)
    # Prevent attempting WS setup too frequently if it keeps failing immediately
    last_attempt = tk_d.get(
        "last_ws_setup_attempt_ts", datetime.min.replace(tzinfo=timezone.utc)
    )
    if (now_ws_setup - last_attempt) < timedelta(
        seconds=30
    ):  # Don't retry within 30s of the last attempt
        # print(f"DEBUG WS_SETUP [{tk_mint[:6]}]: Last WS setup attempt too recent. Skipping.") # Too verbose
        return False  # Too soon to retry

    tk_d["last_ws_setup_attempt_ts"] = now_ws_setup  # Update last attempt timestamp

    # Change: Get the PROVIDED LP address directly from token data
    pair_addr = tk_d.get("lp_address")

    # If the provided LP address is missing from the token data (should not happen if initialize was called correctly)
    if not pair_addr:
        reason = "LP address missing in token data. Cannot proceed with WS setup."
        print(
            f"  {Fore.RED}FATAL WS SETUP [{tk_mint[:6]}]: {reason}. WS setup failed.{Style.RESET_ALL}"
        )
        tk_d["ws_setup_failed_reason"] = reason
        tk_d["ws_failed"] = True  # Mark as persistently failed
        tk_d["ws_setup_pending"] = False  # No longer pending, it failed
        return False  # Setup failed

    print(
        f"🔬 Attempting WS setup for DYNAMIC token {tk_mint[:6]}.. ({tk_d.get('symbol','N/A')}) on PROVIDED LP pair {pair_addr[:6]}.."
    )

    # Change: Remove all pair discovery/refetch logic from here.
    # We are relying on the LP address being *provided* in tk_d.
    # We do NOT need to call fetch_moralis_pair_info_async or fetch_dexscreener_pair_info_async
    # to find the pair address here.

    # Determine Base and Quote Mint for the LP token accounts.
    # The base mint is the token we are tracking (tk_mint).
    # The quote mint is assumed to be SOL based on the context of Pump.fun/graduated_tokens.txt.
    base_m = tk_mint
    quote_m = SOL_MINT_ADDRESS  # Assumption: LP is paired with SOL

    # Get Base Token Decimals (should be in tk_d from initialize, but ensure)
    base_decs = tk_d.get("total_supply_decimals")
    if base_decs is None:
        # This case should ideally be handled in initialize_dynamic_token.
        # If it's still missing, it's a critical failure for price calculation.
        reason = "Base token decimals missing in token data. Cannot calculate WS price."
        print(
            f"  {Fore.RED}FATAL WS SETUP [{tk_mint[:6]}]: {reason}. WS setup failed.{Style.RESET_ALL}"
        )
        tk_d["ws_setup_failed_reason"] = reason
        tk_d["ws_failed"] = True
        tk_d["ws_setup_pending"] = False
        return False  # Setup failed

    # Quote decimals for SOL are always 9
    quote_decs = 9

    # Step 4: Fetch LP Token Account Public Keys using Helius
    # We need the public keys of the token accounts *within* the provided LP pair address
    if not HELIUS_API_KEY:
        reason = "HELIUS_API_KEY missing. Cannot fetch LP token accounts for WS setup."
        print(
            f"  {Fore.RED}FATAL WS SETUP [{tk_mint[:6]}]: {reason}. WS setup failed.{Style.RESET_ALL}"
        )
        tk_d["ws_setup_failed_reason"] = reason
        tk_d["ws_failed"] = True
        tk_d["ws_setup_pending"] = False
        return False

    print(
        f"  [{tk_mint[:6]}]: Fetching LP token accounts for pair owner: {pair_addr[:6]}.. using Helius."
    )
    lp_accs = []
    helius_lp_acc_retries = 0
    max_helius_lp_acc_retries = 5
    helius_lp_acc_retry_delay = 2
    while not lp_accs and helius_lp_acc_retries < max_helius_lp_acc_retries:
        if helius_lp_acc_retries > 0:
            await asyncio.sleep(helius_lp_acc_retry_delay)
            print(
                f"  [{tk_mint[:6]}]: Retrying Helius LP account fetch ({helius_lp_acc_retries}/{max_helius_lp_acc_retries})..."
            )
        # Use the provided LP address to get accounts owned by it
        lp_accs = await fetch_token_accounts_by_owner_helius_async(pair_addr)
        helius_lp_acc_retries += 1

    if not lp_accs:
        reason = f"No LP token accounts found from Helius for pair {pair_addr[:10]}.. after {max_helius_lp_acc_retries} attempts. Cannot subscribe to balances."
        print(
            f"  {Fore.RED}FATAL WS SETUP [{tk_mint[:6]}]: {reason}. WS setup failed.{Style.RESET_ALL}"
        )
        tk_d["ws_setup_failed_reason"] = reason
        tk_d["ws_failed"] = True
        tk_d["ws_setup_pending"] = False
        return False

    # Find the specific base and quote token account PKS within the LP accounts list
    base_acc_pk, quote_acc_pk = None, None
    for acc in lp_accs:
        # Helius returns account data in a specific structure
        mint_found = (
            acc.get("account", {})
            .get("data", {})
            .get("parsed", {})
            .get("info", {})
            .get("mint")
        )
        pk_found = acc.get("pubkey")

        if (
            mint_found == base_m
        ):  # Check if this account holds the token we are tracking
            base_acc_pk = pk_found
        elif mint_found == quote_m:  # Check if this account holds the quote token (SOL)
            quote_acc_pk = pk_found

    if not base_acc_pk or not quote_acc_pk:
        reason = f"Could not find both Base ({base_m[:6]}..) and Quote ({quote_m[:6]}..) token accounts within LP {pair_addr[:6]}.. accounts from Helius. Base Found: {bool(base_acc_pk)}, Quote Found: {bool(quote_acc_pk)}. Cannot subscribe."
        print(
            f"  {Fore.RED}FATAL WS SETUP [{tk_mint[:6]}]: {reason}. WS setup failed.{Style.RESET_ALL}"
        )
        tk_d["ws_setup_failed_reason"] = reason
        tk_d["ws_failed"] = True
        tk_d["ws_setup_pending"] = False
        return False

    # Step 5: Store final pair info (including LP token account PKs) and start WS tasks
    tk_d["pair_info"] = {
        "pair_address": pair_addr,  # The provided LP address
        "base_mint": base_m,  # tk_mint
        "base_decimals": base_decs,
        "quote_mint": quote_m,  # SOL_MINT_ADDRESS
        "quote_decimals": quote_decs,  # 9 for SOL
        "dex_base_token_account": base_acc_pk,  # LP Account PK holding base tokens
        "dex_quote_token_account": quote_acc_pk,  # LP Account PK holding quote tokens
    }
    # Initialize raw balances to None, they will be populated by WS updates
    tk_d["ws_base_balance_raw"], tk_d["ws_quote_balance_raw"] = None, None

    # Create the WS subscription tasks for the two LP token accounts
    task_base = asyncio.create_task(
        subscribe_to_lp_account_helius(base_acc_pk, tk_mint, "base")
    )
    task_quote = asyncio.create_task(
        subscribe_to_lp_account_helius(quote_acc_pk, tk_mint, "quote")
    )
    tk_d["ws_tasks"] = [task_base, task_quote]

    # Mark WS setup as complete and successful
    tk_d["ws_setup_pending"] = False
    tk_d["ws_setup_failed_reason"] = None
    tk_d["ws_failed"] = False  # Reset this flag in case it was set earlier

    print(
        f"✅ WS tracking initiated for DYNAMIC token {tk_mint[:6]} ({tk_d.get('symbol','N/A')}) on PROVIDED LP pair {pair_addr[:6]}.. (Base Acc: {base_acc_pk[:6]}.., Quote Acc: {quote_acc_pk[:6]}..)"
    )

    # Step 6: Fetch initial pair metrics (like pairCreatedAt) and pre-detection OHLCV data
    # Use the provided LP address for this fetch. Only do this if the initial metrics
    # haven't been fetched and stored yet (checked via price_at_detection_usd or pair_created_at_timestamp_ms being None).

    # Fetch initial pair metrics for the provided LP address using DexScreener
    # This gets details like pairCreatedAt, initial price, marketCap, liquidity, etc.
    # We only need to do this *once* successfully per token initialization.
    if (
        tk_d.get("pair_created_at_timestamp_ms") is None
        or tk_d.get("price_at_detection_usd") is None
    ):
        print(
            f"  [{tk_mint[:6]}]: Fetching initial metrics for PROVIDED LP pair {pair_addr[:6]}.. from DexScreener..."
        )
        initial_pair_metrics = await fetch_dexscreener_pair_info_async(
            pair_addr, is_pair_address=True
        )

        if initial_pair_metrics:
            # Store this initial data. It will be used for pre-detection metrics and as a base
            # for subsequent periodic refreshes in print_and_collect_metrics.
            tk_d["pair_info_raw_dexs"] = initial_pair_metrics
            # Use the pair_metrics_last_fetched timestamp key
            tk_d["pair_metrics_last_fetched"] = now_ws_setup

            # Update initial metrics in tk_d based on the fetched data
            pc_ms = initial_pair_metrics.get("pairCreatedAt")
            if pc_ms is not None:
                try:
                    pc_dt = datetime.fromtimestamp(pc_ms / 1000, tz=timezone.utc)
                    tk_d["pair_created_at_timestamp_ms"] = pc_ms
                    # Calculate approximate time to graduate (time from pair creation to detection)
                    # Assumes detection time is roughly tk_d["start_time"].
                    start_time = tk_d["start_time"]
                    if pc_dt < start_time:
                        tk_d["approx_time_to_graduate_seconds"] = round(
                            (start_time - pc_dt).total_seconds()
                        )
                    else:
                        print(
                            f"  {Fore.YELLOW}WARN WS SETUP [{tk_mint[:6]}]: Pair creation time {pc_dt} from DexScreener is in the future. Cannot calculate approx time to graduate.{Style.RESET_ALL}"
                        )
                except (ValueError, TypeError) as e_ts:
                    print(
                        f"  {Fore.YELLOW}WARN WS SETUP [{tk_mint[:6]}]: Invalid pairCreatedAt timestamp {pc_ms}: {e_ts} from DexScreener. Cannot calculate age/time to graduate.{Style.RESET_ALL}"
                    )
                    tk_d["pair_created_at_timestamp_ms"] = (
                        None  # Ensure it's None if invalid
                    )

            p_detect_lp = initial_pair_metrics.get("priceUsd")
            if p_detect_lp is not None:
                try:
                    tk_d["price_at_detection_usd"] = float(p_detect_lp)
                except (ValueError, TypeError):
                    print(
                        f"  {Fore.YELLOW}WARN WS SETUP [{tk_mint[:6]}]: Invalid priceUsd '{p_detect_lp}' in initial pair data from DexScreener.{Style.RESET_ALL}"
                    )
                    tk_d["price_at_detection_usd"] = None  # Ensure it's None if invalid

            # Now fetch pre-detection historical OHLCV using the fetched pair data
            pair_creation_ts_ms_fetched = tk_d.get("pair_created_at_timestamp_ms")
            price_at_detection_fetched = tk_d.get("price_at_detection_usd")

            # Only fetch history if we got a valid pair address (we did), creation time, price,
            # haven't fetched history before, and have a Moralis key.
            if (
                pair_addr is not None  # Should always be true here
                and pair_creation_ts_ms_fetched is not None
                and price_at_detection_fetched
                is not None  # Need a valid price at detection
                and tk_d.get("pre_detection_ath_usd")
                is None  # Only fetch if pre-detection history is not populated
                and MORALIS_API_KEY  # Need Moralis for history
            ):
                detect_ts_ms = int(tk_d["start_time"].timestamp() * 1000)
                # Fetch history from pair creation up to detection time (or slightly before)
                if pair_creation_ts_ms_fetched < detect_ts_ms:
                    print(
                        f"  [{tk_mint[:6]}]: Fetching pre-detection history ({pair_creation_ts_ms_fetched} to {detect_ts_ms}) after initial pair fetch..."
                    )
                    hist_cands = await fetch_historical_ohlcv_moralis_async(
                        pair_addr,
                        pair_creation_ts_ms_fetched,
                        detect_ts_ms,
                        "5m",
                        limit=200,  # Fetch up to 200 candles
                    )
                    if hist_cands:
                        print(
                            f"  [{tk_mint[:6]}]: Received {len(hist_cands)} pre-detection candles."
                        )
                        tk_d["pre_detection_candles_count"] = len(hist_cands)

                        # Calculate pre-detection ATH, ATL, Volume from history
                        highs = [
                            c.get("high")
                            for c in hist_cands
                            if c is not None and c.get("high") is not None
                        ]
                        lows = [
                            c.get("low")
                            for c in hist_cands
                            if c is not None and c.get("low") is not None
                        ]
                        vols = [
                            c.get("volume")
                            for c in hist_cands
                            if c is not None and c.get("volume") is not None
                        ]

                        tk_d.update(
                            {
                                "pre_detection_ath_usd": max(highs) if highs else None,
                                "pre_detection_atl_usd": min(lows) if lows else None,
                                "pre_detection_volume_usd": sum(vols) if vols else None,
                            }
                        )
                        print(
                            f"  [{tk_mint[:6]}]: Pre-detection ATH: {fmt_val(tk_d['pre_detection_ath_usd'], '.6f', cur=True)}, ATL: {fmt_val(tk_d['pre_detection_atl_usd'], '.6f', cur=True)}, Volume: {fmt_val(tk_d['pre_detection_volume_usd'], ',.0f', cur=True)}"
                        )
                    else:
                        print(f"  [{tk_mint[:6]}]: No pre-detection history found.")
                        tk_d["pre_detection_candles_count"] = (
                            0  # Ensure count is 0 if no candles found
                        )
                # else: (pair creation time >= detection time, or invalid timestamps)
                # print(f"DEBUG WS SETUP [{tk_mint[:6]}]: Skipping pre-detection history fetch - Pair creation time not before detection time or invalid timestamps.")
            # else: (initial_pair_metrics was None/empty)
            print(
                f"  [{tk_mint[:6]}]: Failed to fetch initial pair metrics for PROVIDED LP pair {pair_addr[:6]}.. from DexScreener. Pre-detection history fetch skipped."
            )

    # else: (initial metrics were already populated)
    # print(f"DEBUG WS SETUP [{tk_mint[:6]}]: Initial pair metrics and pre-detection history already populated. Skipping initial fetch.")

    return True  # Setup completed successfully if we got here and pair_info is set (meaning LP accounts were found and WS tasks started)


# --- Modified function to use the stored LP address for periodic metrics fetch and holder exclusion ---
async def print_and_collect_token_metrics_dynamic(tk_mint, all_moralis_prices):
    """
    Collects and formats metrics for a single tracked token using its provided LP address.
    Updates token state, prepares data for reporting, and broadcasts token_update messages.
    """
    global current_sol_usd_price, HELIUS_API_KEY, MORALIS_API_KEY, MODEL_FEATURES, tracked_tokens  # Ensure tracked_tokens is global

    if tk_mint not in tracked_tokens:
        return

    tk_d = tracked_tokens[tk_mint]
    now_utc = datetime.now(timezone.utc)

    report_data = {"token_mint": tk_mint}
    # report_timestamp_utc will be set precisely before broadcasting
    report_data["tracking_start_utc"] = tk_d["start_time"].isoformat()

    lp_address_provided = tk_d.get("lp_address")

    if not lp_address_provided:
        print(
            f"[ERROR METRICS] No LP address for {tk_mint[:6]}. Cannot update pair metrics."
        )
        # Optionally, append a minimal snapshot or decide if token should be removed
        # For now, we'll return, preventing further processing for this token in this cycle.
        # If this is a persistent issue, the token might never get fully processed.
        # Consider if `_cleanup_and_remove_token` should be called if LP is consistently missing.
        return

    # --- Phase 1: Update Pair Metrics (DexScreener for the PROVIDED LP) ---
    needs_pair_metrics_refresh = (
        now_utc
        - tk_d.get(
            "pair_metrics_last_fetched", datetime.min.replace(tzinfo=timezone.utc)
        )
    ) > timedelta(seconds=DATA_REST_UPDATE_INTERVAL)
    dexs_d_raw_current = tk_d.get("pair_info_raw_dexs")

    if needs_pair_metrics_refresh:
        newly_fetched_pair_metrics = await fetch_dexscreener_pair_info_async(
            token_mint_or_pair_address=lp_address_provided,
            is_pair_address=True,
        )
        if newly_fetched_pair_metrics:
            tk_d["pair_info_raw_dexs"] = newly_fetched_pair_metrics
            tk_d["pair_metrics_last_fetched"] = now_utc
            dexs_d_raw_current = newly_fetched_pair_metrics
        # If fetch fails, dexs_d_raw_current remains the old data (or None if never fetched)

    # --- Phase 2: Populate Report Data ---
    report_data.update(
        {
            k: tk_d.get(k)
            for k in [
                "approx_time_to_graduate_seconds",
                "price_at_detection_usd",
                "pre_detection_ath_usd",
                "pre_detection_atl_usd",
                "pre_detection_volume_usd",
                "pre_detection_candles_count",
                "symbol",
                "name",
                "total_supply",
                "total_supply_decimals",
                "time_to_100k_mcap_seconds",
                "time_to_1m_mcap_seconds",  # Mcap milestones
                "ath_usd_price_ws",
                "atl_usd_price_ws",  # These are actually tk_d["ath_price"] / tk_d["atl_price"]
            ]
        }
    )
    # Correctly map ath/atl from tracking start
    report_data["ath_usd_price_ws"] = tk_d.get("ath_price")
    report_data["atl_usd_price_ws"] = tk_d.get("atl_price")

    sym = report_data.get("symbol", "N/A")  # For console logs

    if tk_d.get("pair_created_at_timestamp_ms") is not None:
        try:
            pc_dt_report = datetime.fromtimestamp(
                tk_d["pair_created_at_timestamp_ms"] / 1000, tz=timezone.utc
            )
            report_data["pair_created_at_utc"] = pc_dt_report.isoformat()
        except:
            report_data["pair_created_at_utc"] = None
    else:
        report_data["pair_created_at_utc"] = None

    report_data["time_since_detection_seconds"] = round(
        (now_utc - tk_d["start_time"]).total_seconds()
    )

    price_ws_val_for_report = tk_d.get("current_usd_price_from_ws")
    report_data["current_usd_price_ws"] = price_ws_val_for_report
    hist_ta = tk_d.get("price_history_ws_usd", [])

    if tk_d.get("ath_timestamp"):
        report_data["ath_timestamp_utc"] = tk_d["ath_timestamp"].isoformat()
    if tk_d.get("atl_timestamp"):
        report_data["atl_timestamp_utc"] = tk_d["atl_timestamp"].isoformat()

    if (
        hist_ta
        and price_ws_val_for_report is not None
        and not np.isnan(price_ws_val_for_report)
        and price_ws_val_for_report > 0
        and len(hist_ta) >= 2
    ):
        report_data["price_velocity_30s_pct"] = get_price_delta(
            hist_ta, now_utc, price_ws_val_for_report, 0.5
        )
        for m_delta in [1, 5, 15]:
            report_data[f"price_delta_{m_delta}m_ws"] = get_price_delta(
                hist_ta, now_utc, price_ws_val_for_report, m_delta
            )
    else:
        report_data["price_velocity_30s_pct"] = None
        for m_delta in [1, 5, 15]:
            report_data[f"price_delta_{m_delta}m_ws"] = None

    if dexs_d_raw_current:
        try:
            report_data["current_usd_price_dexscreener"] = (
                float(dexs_d_raw_current.get("priceUsd"))
                if dexs_d_raw_current.get("priceUsd") is not None
                else None
            )
        except:
            report_data["current_usd_price_dexscreener"] = None
        for tf in ["m5", "h1", "h6", "h24"]:
            report_data[f"dexs_price_change_{tf}"] = dexs_d_raw_current.get(
                "priceChange", {}
            ).get(tf)
            report_data[f"dexs_volume_{tf}"] = dexs_d_raw_current.get("volume", {}).get(
                tf
            )
            report_data[f"dexs_txns_{tf}_buys"] = (
                dexs_d_raw_current.get("txns", {}).get(tf, {}).get("buys")
            )
            report_data[f"dexs_txns_{tf}_sells"] = (
                dexs_d_raw_current.get("txns", {}).get(tf, {}).get("sells")
            )
        report_data.update(
            {
                "dexs_pair_address": lp_address_provided,
                "dexs_dex_id": dexs_d_raw_current.get("dexId"),
                "dexs_fdv": dexs_d_raw_current.get("fdv"),
            }
        )
        report_data["dexs_liquidity_usd"] = dexs_d_raw_current.get("liquidity", {}).get(
            "usd"
        )
        try:
            report_data["dexs_market_cap_reported"] = (
                float(dexs_d_raw_current.get("marketCap"))
                if dexs_d_raw_current.get("marketCap") is not None
                else None
            )
        except:
            report_data["dexs_market_cap_reported"] = None
        report_data["raw_pair_quote_mint"] = dexs_d_raw_current.get(
            "quoteToken", {}
        ).get("address")
        if dexs_d_raw_current.get("pairCreatedAt") is not None:
            try:
                current_ts_ms = int(now_utc.timestamp() * 1000)
                pair_created_ts_ms_val = dexs_d_raw_current.get(
                    "pairCreatedAt"
                )  # Use a different variable name
                if (
                    pair_created_ts_ms_val is not None
                    and current_ts_ms >= pair_created_ts_ms_val
                ):
                    report_data["dexs_pair_age_mins"] = round(
                        (current_ts_ms - pair_created_ts_ms_val) / 60000
                    )
            except:
                report_data["dexs_pair_age_mins"] = None

    # Moralis Batch Prices (already in all_moralis_prices)
    m_price_d = all_moralis_prices.get(tk_mint, {})
    try:
        report_data["current_usd_price_moralis"] = (
            float(m_price_d.get("usdPrice"))
            if m_price_d and m_price_d.get("usdPrice") is not None
            else None
        )
    except:
        report_data["current_usd_price_moralis"] = None

    # Moralis Analytics & Holders (fetch if cache expired)
    m_an_d, m_hold_d = {}, {}  # Initialize
    if MORALIS_API_KEY:
        endpoints_to_fetch = {}
        if (
            now_utc
            - tk_d.get(
                "moralis_analytics_last_fetched",
                datetime.min.replace(tzinfo=timezone.utc),
            )
        ) > timedelta(minutes=5):
            endpoints_to_fetch["analytics"] = (
                "last_moralis_analytics_data",
                f"https://deep-index.moralis.io/api/v2.2/tokens/{tk_mint}/analytics?chain=solana",
            )
        if (
            now_utc
            - tk_d.get(
                "moralis_holders_last_fetched",
                datetime.min.replace(tzinfo=timezone.utc),
            )
        ) > timedelta(
            minutes=0.2
        ):  # Frequent for holders example
            endpoints_to_fetch["holders"] = (
                "last_moralis_holders_data",
                f"https://solana-gateway.moralis.io/token/mainnet/holders/{tk_mint}",
            )

        for key, (data_key_tkd, url_tkd) in endpoints_to_fetch.items():
            try:
                async with asyncio.timeout(15):
                    resp = await asyncio.to_thread(
                        requests.get,
                        url_tkd,
                        headers={
                            "X-API-Key": MORALIS_API_KEY,
                            "Accept": "application/json",
                        },
                    )
                resp.raise_for_status()
                tk_d[data_key_tkd] = resp.json()
                tk_d[f"moralis_{key}_last_fetched"] = now_utc
            except Exception as e_moralis:
                print(
                    f"[WARN Moralis] Failed {key} for {tk_mint[:6]}: {type(e_moralis).__name__}"
                )
            finally:
                tk_d.setdefault(data_key_tkd, {})

        m_an_d = tk_d.get("last_moralis_analytics_data", {})
        m_hold_d = tk_d.get("last_moralis_holders_data", {})

    if m_an_d and isinstance(m_an_d.get("result"), dict):
        res_an = m_an_d["result"]
        for tf_key, tf_moralis in [
            ("5m", "5m"),
            ("1h", "1h"),
            ("6h", "6h"),
            ("24h", "24h"),
        ]:
            report_data[f"moralis_volume_{tf_key}"] = (
                float(res_an.get("totalBuyVolume", {}).get(tf_moralis, 0.0))
                if res_an.get("totalBuyVolume", {}).get(tf_moralis) is not None
                else None
            )
            report_data[f"moralis_sell_volume_{tf_key}"] = (
                float(res_an.get("totalSellVolume", {}).get(tf_moralis, 0.0))
                if res_an.get("totalSellVolume", {}).get(tf_moralis) is not None
                else None
            )
            report_data[f"moralis_total_buyers_{tf_key}"] = (
                int(res_an.get("totalBuyers", {}).get(tf_moralis, 0))
                if res_an.get("totalBuyers", {}).get(tf_moralis) is not None
                else None
            )
            report_data[f"moralis_total_sellers_{tf_key}"] = (
                int(res_an.get("totalSellers", {}).get(tf_moralis, 0))
                if res_an.get("totalSellers", {}).get(tf_moralis) is not None
                else None
            )
            report_data[f"moralis_total_buys_{tf_key}"] = (
                int(res_an.get("totalBuys", {}).get(tf_moralis, 0))
                if res_an.get("totalBuys", {}).get(tf_moralis) is not None
                else None
            )
            report_data[f"moralis_total_sells_{tf_key}"] = (
                int(res_an.get("totalSells", {}).get(tf_moralis, 0))
                if res_an.get("totalSells", {}).get(tf_moralis) is not None
                else None
            )
        report_data["moralis_total_fdv"] = res_an.get("totalFullyDilutedValuation")
    if m_hold_d and isinstance(m_hold_d, dict):
        report_data["moralis_total_holders"] = m_hold_d.get("totalHolders")
        for chg_key, m_chg_key in [
            ("5min", "5min"),
            ("1h", "1h"),
            ("6h", "6h"),
            ("24h", "24h"),
            ("3d", "3d"),
            ("7d", "7d"),
            ("30d", "30d"),
        ]:
            report_data[f"moralis_holder_change_{chg_key}_chg"] = (
                m_hold_d.get("holderChange", {}).get(m_chg_key, {}).get("change")
            )
            report_data[f"moralis_holder_change_{chg_key}_pct"] = (
                m_hold_d.get("holderChange", {}).get(m_chg_key, {}).get("percentage")
            )
        holder_dist_data = m_hold_d.get("holderDistribution")
        if isinstance(holder_dist_data, dict):
            for dist_key, m_dist_key in [
                ("whales", "whales"),
                ("sharks", "sharks"),
                ("dolphins", "dolphins"),
                ("fish", "fish"),
                ("octopus", "octopus"),
                ("crabs", "crabs"),
                ("shrimps", "shrimps"),
            ]:
                report_data[f"moralis_holder_dist_{dist_key}"] = holder_dist_data.get(
                    m_dist_key
                )
        else:
            for dist_key in [
                "whales",
                "sharks",
                "dolphins",
                "fish",
                "octopus",
                "crabs",
                "shrimps",
            ]:
                report_data[f"moralis_holder_dist_{dist_key}"] = None
        report_data["moralis_liquidity_usd"] = m_hold_d.get("totalLiquidity")

    # Calculated Mcap
    total_supply_val = tk_d.get("total_supply")  # Renamed variable
    if (
        total_supply_val is not None
        and total_supply_val > 0
        and report_data.get("current_usd_price_ws") is not None
        and not np.isnan(report_data["current_usd_price_ws"])
        and report_data["current_usd_price_ws"] >= 0
    ):
        report_data["calculated_mcap_ws"] = (
            report_data["current_usd_price_ws"] * total_supply_val
        )
    else:
        report_data["calculated_mcap_ws"] = None

    # TA Indicators
    # (TA calculation logic from previous script, ensuring `prices_s` is correctly populated from `hist_ta`)
    standard_ta_features = {
        "ta_rsi_14_1m",
        "ta_sma_20_1m",
        "ta_ema_20_1m",
        "ta_macd_line_1m",
        "ta_macd_signal_1m",
        "ta_bb_high_1m",
        "ta_bb_mid_1m",
        "ta_bb_low_1m",
        "ta_rsi_14_5m",
        "ta_sma_100_5m",
        "ta_ema_100_5m",
        "ta_macd_line_5m",
        "ta_macd_signal_5m",
        "ta_bb_high_5m",
        "ta_bb_mid_5m",
        "ta_bb_low_5m",
        "ta_rsi_14_15m",
        "ta_sma_300_15m",
        "ta_ema_300_15m",
        "ta_macd_line_15m",
        "ta_macd_signal_15m",
        "ta_bb_high_15m",
        "ta_bb_mid_15m",
        "ta_bb_low_15m",
        "ta_rsi_14_1h",
        "ta_sma_1200_1h",
        "ta_ema_1200_1h",
        "ta_macd_line_1h",
        "ta_macd_signal_1h",
        "ta_bb_high_1h",
        "ta_bb_mid_1h",
        "ta_bb_low_1h",
    }
    all_needed_ta_features = (
        standard_ta_features.copy()
    )  # Use copy if MODEL_FEATURES might modify it
    if MODEL_FEATURES:
        all_needed_ta_features.update(f for f in MODEL_FEATURES if f.startswith("ta_"))

    if hist_ta and len(hist_ta) > 1 and all_needed_ta_features:
        valid_prices = [
            p_val
            for ts, p_val in hist_ta
            if p_val is not None and not np.isnan(p_val) and p_val >= 0
        ]
        if len(valid_prices) > 1:
            prices_s = pd.Series(valid_prices, dtype=float).dropna()
            if (
                len(prices_s) > 1
            ):  # Ensure series is not empty after dropna and still has enough points
                for feature_name in all_needed_ta_features:
                    try:
                        parts = feature_name.split("_")
                        ta_type = parts[1]
                        if ta_type == "bb" and len(parts) >= 3:
                            band_type = parts[2]
                            window = 20
                            ndev = 2
                            if len(prices_s) >= window:
                                bb_indicator = ta.volatility.BollingerBands(
                                    prices_s,
                                    window=window,
                                    window_dev=ndev,
                                    fillna=False,
                                )
                                if band_type == "high":
                                    report_data[feature_name] = round(
                                        bb_indicator.bollinger_hband().iloc[-1], 6
                                    )
                                elif band_type == "mid":
                                    report_data[feature_name] = round(
                                        bb_indicator.bollinger_mavg().iloc[-1], 6
                                    )
                                elif band_type == "low":
                                    report_data[feature_name] = round(
                                        bb_indicator.bollinger_lband().iloc[-1], 6
                                    )
                                else:
                                    report_data[feature_name] = None
                            else:
                                report_data[feature_name] = None
                        elif ta_type in ["rsi", "sma", "ema"] and len(parts) >= 3:
                            try:
                                window = int(parts[2])
                            except:
                                window = None
                            if window and window > 0 and len(prices_s) >= window:
                                if ta_type == "rsi":
                                    report_data[feature_name] = round(
                                        ta.momentum.RSIIndicator(
                                            prices_s, window=window, fillna=False
                                        )
                                        .rsi()
                                        .iloc[-1],
                                        2,
                                    )
                                elif ta_type == "sma":
                                    report_data[feature_name] = round(
                                        ta.trend.SMAIndicator(
                                            prices_s, window=window, fillna=False
                                        )
                                        .sma_indicator()
                                        .iloc[-1],
                                        6,
                                    )
                                elif ta_type == "ema":
                                    report_data[feature_name] = round(
                                        ta.trend.EMAIndicator(
                                            prices_s, window=window, fillna=False
                                        )
                                        .ema_indicator()
                                        .iloc[-1],
                                        6,
                                    )
                            else:
                                report_data[feature_name] = None
                        elif ta_type == "macd" and len(parts) >= 3:
                            window_slow, window_fast, window_sign = 26, 12, 9
                            if (
                                parts[2] in ["line", "signal"]
                                and len(prices_s) >= window_slow
                            ):
                                macd_indicator = ta.trend.MACD(
                                    prices_s,
                                    window_slow=window_slow,
                                    window_fast=window_fast,
                                    window_sign=window_sign,
                                    fillna=False,
                                )
                                if parts[2] == "line":
                                    report_data[feature_name] = round(
                                        macd_indicator.macd().iloc[-1], 6
                                    )
                                elif parts[2] == "signal":
                                    report_data[feature_name] = round(
                                        macd_indicator.macd_signal().iloc[-1], 6
                                    )
                            else:
                                report_data[feature_name] = None
                    except Exception:
                        report_data[feature_name] = (
                            None  # Catch any TA calculation error
                        )
            else:  # Not enough valid prices in series
                for feature_name in all_needed_ta_features:
                    report_data[feature_name] = None
        else:  # Not enough valid prices in history list
            for feature_name in all_needed_ta_features:
                report_data[feature_name] = None
    else:  # No WS history or no TA features needed
        for feature_name in all_needed_ta_features:
            report_data[feature_name] = None

    # Top N Holders
    needs_holder_update = False
    if (
        HELIUS_API_KEY and MORALIS_API_KEY
    ):  # Helius for list, Moralis for total (can be redundant)
        if (
            now_utc
            - tk_d.get(
                "top_holders_last_fetched", datetime.min.replace(tzinfo=timezone.utc)
            )
        ) > timedelta(minutes=10):
            needs_holder_update = True
        if needs_holder_update and lp_address_provided:
            helius_holders = await fetch_all_token_holders_helius(tk_mint)
            if helius_holders:
                tk_d["top_holders_data"] = calculate_top_n_holders_summary(
                    helius_holders,
                    tk_d.get("total_supply_decimals"),
                    lp_address_provided,
                    n_vals=(10, 20),
                    max_csv_h=MAX_TOP_HOLDERS_IN_CSV,
                )
                tk_d["top_holders_last_fetched"] = now_utc
    if "top_holders_data" in tk_d and tk_d["top_holders_data"]:
        report_data.update(tk_d["top_holders_data"])
    else:
        for n_val_report in (10, 20):
            report_data[f"percent_held_by_top_{n_val_report}_excl_lp"] = None
        for i_csv_report in range(1, MAX_TOP_HOLDERS_IN_CSV + 1):
            report_data[f"Holder_{i_csv_report}_Pct_Excl_LP"] = None
        report_data[f"console_top_{max((10,20))}_holders_excl_lp"] = (
            []
        )  # Ensure key exists

    # --- Phase N: Broadcast Token Update ---
    report_data["report_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    token_update_message = {
        "type": "token_update",
        "token_mint": tk_mint,
        "symbol": report_data.get("symbol", "N/A"),
        "name": report_data.get("name", "N/A"),
        **report_data,
    }
    if (
        f"console_top_{MAX_TOP_HOLDERS_IN_CSV}_holders_excl_lp" in token_update_message
    ):  # Example of removing a console-only field
        del token_update_message[
            f"console_top_{MAX_TOP_HOLDERS_IN_CSV}_holders_excl_lp"
        ]
    await broadcast_message(token_update_message)
    # --- End of Broadcast ---

    tk_d.setdefault("csv_snapshots", []).append(report_data.copy())

    # --- Console Output ---
    print(f"{'-'*30}")
    console_price_to_show = (
        report_data.get("current_usd_price_ws")
        or report_data.get("current_usd_price_dexscreener")
        or report_data.get("current_usd_price_moralis")
    )
    p_src_str_console = (
        "WS"
        if report_data.get("current_usd_price_ws") is not None
        else (
            "DEXS"
            if report_data.get("current_usd_price_dexscreener") is not None
            else (
                "MORL"
                if report_data.get("current_usd_price_moralis") is not None
                else "N/A"
            )
        )
    )
    price_console_str = (
        fmt_val(console_price_to_show, ".7f", cur=True)
        if console_price_to_show is not None
        and not np.isnan(console_price_to_show)
        and console_price_to_show > 1e-18
        else "N/A"
    )
    mcap_val_console = report_data.get("calculated_mcap_ws") or report_data.get(
        "dexs_market_cap_reported"
    )
    if (
        (mcap_val_console is None or np.isnan(mcap_val_console))
        and console_price_to_show is not None
        and not np.isnan(console_price_to_show)
        and console_price_to_show > 1e-18
        and tk_d.get("total_supply") is not None
        and tk_d["total_supply"] > 0
    ):
        mcap_val_console = console_price_to_show * tk_d["total_supply"]
    mcap_str_console = fmt_val(mcap_val_console, ",.0f", cur=True)
    print(
        f"📊 DYN TK: {tk_mint[:6]}.. ({sym}) on LP {lp_address_provided[:6]}.. {now_utc.strftime('%H:%M:%S Z')} (P Src: {p_src_str_console})"
    )
    print(f"  Data Collection Only Mode")
    print(f"  Price: {price_console_str} | Mcap: {mcap_str_console}")
    d1m_ws = fmt_val(report_data.get("price_delta_1m_ws"), ".2f", pct=True)
    v5m_dx_val = fmt_val(
        report_data.get("dexs_volume_m5"), ",.0f", cur=True
    )  # Renamed for clarity
    age_val = fmt_val(report_data.get("dexs_pair_age_mins"))  # Renamed for clarity
    top10_val_report = report_data.get(
        "percent_held_by_top_10_excl_lp"
    )  # Renamed for clarity
    top10_suffix_report = (
        "(ExLP)"
        if HELIUS_API_KEY
        and lp_address_provided
        and (
            now_utc
            - tk_d.get(
                "top_holders_last_fetched", datetime.min.replace(tzinfo=timezone.utc)
            )
        )
        <= timedelta(minutes=11)
        else (
            "(ExLP-Stale)"
            if HELIUS_API_KEY and lp_address_provided
            else ("(LP unk.)" if HELIUS_API_KEY else "(No Helius)")
        )
    )
    top10_str = fmt_val(top10_val_report, ".1f", pct=True)  # Renamed for clarity
    thold_val = fmt_val(report_data.get("moralis_total_holders"))  # Renamed for clarity
    h24_chg_val = fmt_val(
        report_data.get("moralis_holder_change_24h_pct"), ".2f", pct=True
    )  # Renamed for clarity
    buy5m_val = fmt_val(
        report_data.get("moralis_total_buyers_5m")
    )  # Renamed for clarity
    print(
        f"  Δ1m(WS): {d1m_ws} | Vol(5m Dx): {v5m_dx_val} | Age(m): {age_val} | Top10 {top10_suffix_report}: {top10_str}"
    )
    print(f"  Holders: {thold_val} (Δ24h: {h24_chg_val}) | Buyers(5m M): {buy5m_val}")
    if tk_d.get("ws_setup_pending"):
        print(
            f"  ⚠️ WS Setup: PENDING ({tk_d.get('ws_setup_failed_reason', 'Attempting...')})"
        )
    elif tk_d.get("ws_failed"):
        print(
            f"  🔥 WS FAILED for token ({tk_d.get('ws_setup_failed_reason', 'Persistent errors')})."
        )
    print("-" * 30)


# --- END OF print_and_collect_token_metrics_dynamic FUNCTION ---


# --- Modified function to handle duration-based removal ---
async def update_metrics_for_dynamic_tokens():
    global moralis_batch_prices_cache, moralis_batch_prices_last_fetched, tracked_tokens, MORALIS_API_KEY  # Corrected global statement
    while True:
        now = datetime.now(timezone.utc)
        # Take a snapshot of keys to iterate over, as tk_mint might be removed during iteration
        active_mints_at_cycle_start = list(tracked_tokens.keys())

        # Fetch Moralis batch prices for *all* tracked tokens
        current_batch_prices = {}
        if MORALIS_API_KEY and active_mints_at_cycle_start:
            # Check cache before fetching
            if not moralis_batch_prices_cache or (
                now - moralis_batch_prices_last_fetched
            ) >= timedelta(minutes=MORALIS_BATCH_PRICE_CACHE_DURATION_MINUTES):
                # Pass the list of token mints
                current_batch_prices = await fetch_moralis_batch_prices_async(
                    active_mints_at_cycle_start
                )
            else:
                # Use cached prices
                current_batch_prices = {
                    addr: moralis_batch_prices_cache[addr]
                    for addr in active_mints_at_cycle_start
                    if addr in moralis_batch_prices_cache
                }
        # else: current_batch_prices remains {}

        # Removed Portfolio update logic

        # Process each tracked token
        for tk_mint_dyn in active_mints_at_cycle_start:
            # Ensure the token still exists in tracked_tokens before processing
            if tk_mint_dyn not in tracked_tokens:
                continue  # Skip if removed by another task during iteration

            token_data_dyn = tracked_tokens[tk_mint_dyn]

            # Skip if token is marked inactive (e.g., initialization failed critically)
            # Add logic to clean up tokens that failed initialization critically (e.g., missing decimals)
            if not token_data_dyn.get("is_active", True):
                # If the token is inactive and its WS setup failed critically early on,
                # it won't gather meaningful data anyway. Remove it now.
                # Check for the specific reason set during critical initialization failure
                if (
                    token_data_dyn.get("ws_setup_failed_reason")
                    == "Critical: Decimals not found."
                ):
                    print(
                        f"  {Fore.RED}TOKEN REMOVAL [{tk_mint_dyn[:6]}]: Critical Data Missing (Decimals). Removing.{Style.RESET_ALL}"
                    )
                    # Token initialized but marked inactive due to missing decimals - remove it now.
                    # _cleanup_and_remove_token saves any (minimal) pending snapshots
                    await _cleanup_and_remove_token(
                        tk_mint_dyn, "Critical Data Missing (Decimals)"
                    )
                # else: For other inactivity reasons (like already being cleaned up), just skip
                continue  # Skip print_and_collect_metrics for inactive tokens

            # Attempt WS setup if pending and enough time has passed since last attempt
            if token_data_dyn.get("ws_setup_pending"):
                if now - token_data_dyn.get(
                    "last_ws_setup_attempt_ts",
                    datetime.min.replace(tzinfo=timezone.utc),
                ) > timedelta(
                    seconds=30
                ):  # Retry WS setup every 30 seconds if pending
                    # Create a task to attempt WS setup, which will also fetch initial metrics/history
                    asyncio.create_task(
                        try_complete_ws_setup(tk_mint_dyn, token_data_dyn)
                    )  # Create task, don't await

            # Run the main metrics collection (ML, Sim, Filters are removed within this function)
            # Pass the batch prices for Moralis price source
            await print_and_collect_token_metrics_dynamic(
                tk_mint_dyn, current_batch_prices
            )

            # After processing, check if the token tracking duration has ended.
            # This is now the PRIMARY reason for removing a token that was *actively* tracked.
            # Removed the all_strategies_maxed_trades check as it's not needed.
            # Ensure token still exists after print_and_collect_metrics (it might have been removed if LP missing etc.)
            if tk_mint_dyn in tracked_tokens:
                token_data_dyn = tracked_tokens[
                    tk_mint_dyn
                ]  # Re-get potentially updated data
                if now - token_data_dyn["start_time"] > TRACKING_DURATION:
                    reason_for_stop = f"Tracking duration ({TRACKING_DURATION}) ended"
                    # _cleanup_and_remove_token saves the final snapshots
                    await _cleanup_and_remove_token(tk_mint_dyn, reason_for_stop)
                    continue  # Move to the next token in the loop

            # Note: Critical errors within print_and_collect_metrics (like LP missing)
            # might trigger removal there, which is handled by the 'if tk_mint_dyn not in tracked_tokens' check.

        # Removed Portfolio snapshot recording

        # Wait for the next cycle
        await asyncio.sleep(DATA_REST_UPDATE_INTERVAL)


# --- Modified function to handle the (token, lp) tuple from the reader ---
async def monitor_and_track_new_tokens():
    """
    Periodically checks the graduated_tokens.txt file for new token and LP address pairs.
    Initializes tracking for newly discovered tokens.
    """
    # Access necessary globals (only tracked_tokens is modified)
    global tracked_tokens  # Need tracked_tokens to check if token is already tracked

    print(
        f"👀 Starting DYNAMIC token discovery loop (checking {GRADUATED_TOKENS_FILE} every {TOKEN_DISCOVERY_INTERVAL}s)..."
    )
    while True:
        # Change: This now calls the modified get_new_tokens_from_graduated_file
        # which returns a list of (token_mint, lp_address) tuples
        new_tokens_with_lp = get_new_tokens_from_graduated_file()

        if new_tokens_with_lp:
            # Iterate over each discovered (token_mint, lp_address) pair
            for token_mint, lp_address in new_tokens_with_lp:
                # Double-check if the token is already being tracked before initializing.
                # This is a safety check in case something was added since get_new_tokens ran.
                # Removed check for pending_trade_tasks as simulation is disabled
                if token_mint not in tracked_tokens:
                    # Change: Pass the LP address to the initialization function
                    # initialize_dynamic_token will store this LP and skip discovery.
                    # initialize_dynamic_token returns True if active, False otherwise (e.g., decimals missing)
                    is_active = await initialize_dynamic_token(token_mint, lp_address)

                    # If the token was successfully initialized and is active, attempt WS setup
                    # immediately as WS is needed for the primary price source.
                    # try_complete_ws_setup also fetches initial pair metrics and history.
                    if is_active:
                        # Check if WS setup is pending (it should be if initialization was successful)
                        # Ensure the token is still in tracked_tokens, as initialize might fail critically and remove it
                        if token_mint in tracked_tokens and tracked_tokens[
                            token_mint
                        ].get("ws_setup_pending"):
                            # Create a task to attempt WS setup. This allows monitor_and_track_new_tokens
                            # to quickly process the next token pair from the file without waiting
                            # for the potentially longer WS setup process.
                            # try_complete_ws_setup uses the tk_d (token_data_dyn) from the main loop,
                            # but here we need to pass the token data directly.
                            # A slightly safer way is to re-get the token data from tracked_tokens if it still exists.
                            token_data_after_init = tracked_tokens.get(token_mint)
                            if token_data_after_init and token_data_after_init.get(
                                "ws_setup_pending"
                            ):
                                asyncio.create_task(
                                    try_complete_ws_setup(
                                        token_mint, token_data_after_init
                                    )
                                )
                            # else: WS setup wasn't pending after init, or token was removed immediately.

                    # Add a small delay between initializing tokens read from the file
                    # This helps prevent overwhelming APIs if many tokens appear at once.
                    await asyncio.sleep(0.2)
                # else:
                # print(f"[INFO] Skipping initialization for {token_mint[:6]}.. already in queue/tracked.") # Optional logging for skipped tokens

        # Wait before checking the file again
        await asyncio.sleep(TOKEN_DISCOVERY_INTERVAL)


async def main_dynamic_monitor():
    global current_sol_usd_price
    # Removed checks for ML/Sim specific API keys as they are not used now
    if not HELIUS_API_KEY:
        print(
            "[WARN DYNAMIC] HELIUS_API_KEY missing. Some features (LP accounts, Helius holders) will not work."
        )
    if not MORALIS_API_KEY:
        print(
            "[WARN DYNAMIC] MORALIS_API_KEY missing. Some features (SOL price, metadata, batch prices, analytics, holders, history) will not work."
        )

    # load_offset() # REMOVED
    initialize_csv()
    # Removed load_all_strategies() as ML/Sim is disabled

    print(
        f"🚀 DYNAMIC Token Metrics Collector Started. Reading from: {GRADUATED_TOKENS_FILE}"
    )
    print(f"   Saving reports to: {CSV_REPORT_FILE}")
    print(f"   Processed tokens log: {PROCESSED_TOKENS_LOG_FILE}")  # Added this
    # Removed ML/Sim related file prints
    print(f"   Tracking duration per token: {TRACKING_DURATION}")
    print(f"   Console/CSV update interval: {DATA_REST_UPDATE_INTERVAL}s")
    print(f"   IPC Server will listen on {SERVER_HOST}:{SERVER_PORT}")  # Updated print

    sol_price_updater_task = None
    if MORALIS_API_KEY:
        # Attempt initial SOL price fetch, but handle if it fails
        initial_sol_price = await fetch_sol_usd_price_dexscreener()
        if initial_sol_price is not None and initial_sol_price > 0:
            print(f"   Initial SOL/USD: ${initial_sol_price:.2f}")
        else:
            print(
                f"   [WARN] Failed to fetch initial SOL/USD price. Metrics dependent on SOL price will be impacted."
            )
        # Start periodic updater task
        sol_price_updater_task = asyncio.create_task(
            periodically_update_sol_usd_price()
        )
    else:
        print(f"   [INFO] SOL/USD price updates disabled (Moralis API key missing).")
        # Set current_sol_usd_price to 0 explicitly if Moralis is missing/disabled
        current_sol_usd_price = 0.0

    # --- ADD THIS: Start the IPC server ---
    server = None
    server_task = None  # Initialize to None
    try:
        server = await asyncio.start_server(handle_client, SERVER_HOST, SERVER_PORT)
        # serve_forever() should not be awaited here directly if other tasks are to run concurrently
        # It's better to create a task for it if it needs to be managed by asyncio.gather
        # However, serve_forever() itself manages its loop. We just need to ensure it's started.
        # Let's keep the server object to close it later.
        # The task for serve_forever() will be implicitly managed by the loop if not awaited by gather.
        # For explicit cancellation, we can create a task.
        asyncio.create_task(server.serve_forever())  # Start the server
        print(f"[IPC SERVER] Server started on {SERVER_HOST}:{SERVER_PORT}")
    except Exception as e_server:
        print(f"[IPC SERVER] Failed to start server: {e_server}")
        traceback.print_exc()
        server = None  # Ensure server is None if start fails
    # --- END OF ADDITION ---

    # Tasks to run: monitor file, update metrics loop, SOL price updater (if Moralis key exists)
    tasks_to_run = [monitor_and_track_new_tokens(), update_metrics_for_dynamic_tokens()]
    if sol_price_updater_task:
        tasks_to_run.append(sol_price_updater_task)
    # The server task runs independently once started with serve_forever

    try:
        # Run tasks concurrently
        await asyncio.gather(*tasks_to_run)
    except asyncio.CancelledError:
        print("[INFO DYNAMIC] Main tasks cancelled.")
    except Exception as e_main:
        # Handle any unhandled exceptions in the main execution
        print(
            f"{Fore.RED}[FATAL ERROR DYNAMIC] Unhandled exception in main: {type(e_main).__name__} - {e_main}{Style.RESET_ALL}"
        )
        traceback.print_exc()
    finally:
        print("[INFO DYNAMIC] Shutting down tasks...")
        # Cancel all other running tasks (excluding the current one)
        all_tasks = asyncio.all_tasks()
        current_task = asyncio.current_task()
        tasks_to_cancel = [
            t for t in all_tasks if t is not current_task and not t.done()
        ]
        if tasks_to_cancel:
            print(f"   Cancelling {len(tasks_to_cancel)} other tasks...")
            for task in tasks_to_cancel:
                task.cancel()
            await asyncio.gather(*tasks_to_cancel, return_exceptions=True)

        # --- ADD THIS: Close the server ---
        if server:  # Check if server object exists
            print("[IPC SERVER] Closing server...")
            server.close()
            try:
                await asyncio.wait_for(
                    server.wait_closed(), timeout=2.0
                )  # Wait for server to close with timeout
                print("[IPC SERVER] Server closed.")
            except asyncio.TimeoutError:
                print("[IPC SERVER] Timeout waiting for server to close.")
            except Exception as e_server_close:
                print(f"[IPC SERVER] Error closing server: {e_server_close}")
        # --- END OF ADDITION ---

        print("👋 Exiting DYNAMIC Token Metrics Collector.")


def cleanup_on_exit_dynamic():
    print("\n🧹 Performing DYNAMIC monitor cleanup...")
    # save_offset() # REMOVED
    now_exit = datetime.now(timezone.utc)

    remaining_mints = list(tracked_tokens.keys())
    if remaining_mints:
        print(
            f"   Saving snapshots for {len(remaining_mints)} remaining tracked tokens..."
        )
        try:
            asyncio.run(cleanup_remaining_tokens_async(remaining_mints, now_exit))
        except Exception as e_async_cleanup:
            print(f"   [ERROR] Async cleanup on exit failed: {e_async_cleanup}")
            traceback.print_exc()

    print("🧼 DYNAMIC Cleanup complete.")


# --- Modified cleanup function on exit ---
def cleanup_on_exit_dynamic():
    print("\n🧹 Performing DYNAMIC monitor cleanup...")
    now_exit = datetime.now(timezone.utc)

    # Removed simulation/portfolio specific cleanup (force sell positions, plot)

    # Ensure snapshots for any remaining tracked tokens are saved on exit
    # Iterate over a copy of keys because _cleanup_and_remove_token modifies tracked_tokens
    remaining_mints = list(tracked_tokens.keys())
    if remaining_mints:
        print(
            f"   Saving snapshots for {len(remaining_mints)} remaining tracked tokens..."
        )
        # Need to call _cleanup_and_remove_token which is async, from sync atexit.
        # This requires running an event loop briefly.
        try:
            # Pass the list of mints and the exit timestamp to the async cleanup helper
            asyncio.run(cleanup_remaining_tokens_async(remaining_mints, now_exit))
        except Exception as e_async_cleanup:
            print(f"   [ERROR] Async cleanup on exit failed: {e_async_cleanup}")
            traceback.print_exc()
    # else: No remaining tokens, no snapshots to save

    print("🧼 DYNAMIC Cleanup complete.")


# Helper async function to perform cleanup for remaining tokens from atexit
async def cleanup_remaining_tokens_async(mints_to_cleanup, exit_timestamp):
    # Use a set to keep track of tokens successfully cleaned up to avoid duplicate efforts
    cleaned_up_mints = set()

    for tk_mint_cleanup_val in mints_to_cleanup:
        # Check if token is still tracked before attempting cleanup
        tk_d_cleanup_val = tracked_tokens.get(tk_mint_cleanup_val)

        # Only attempt cleanup if token data still exists and hasn't been cleaned up already
        if tk_d_cleanup_val and tk_mint_cleanup_val not in cleaned_up_mints:
            try:
                # Manually set end time for snapshots before cleanup IF it wasn't already set
                if tk_d_cleanup_val.get("csv_snapshots"):
                    for snap_r_val in tk_d_cleanup_val["csv_snapshots"]:
                        snap_r_val.setdefault(
                            "tracking_end_utc", exit_timestamp.isoformat()
                        )
                # Call the main cleanup function. This function handles saving snapshots and removing from tracked_tokens.
                await _cleanup_and_remove_token(
                    tk_mint_cleanup_val, "Script Exit Cleanup"
                )
                cleaned_up_mints.add(tk_mint_cleanup_val)  # Mark as cleaned up

            except Exception as e_single_cleanup:
                print(
                    f"   [ERROR] Failed to cleanup token {tk_mint_cleanup_val[:6]}.. on exit: {e_single_cleanup}"
                )
                traceback.print_exc()
        # else: Token was already removed or data is missing, nothing to do


if __name__ == "__main__":
    colorama.init(autoreset=True)
    # Register cleanup_on_exit_dynamic to run when the script exits
    atexit.register(cleanup_on_exit_dynamic)

    try:
        # Run the main async function
        asyncio.run(main_dynamic_monitor())
    except KeyboardInterrupt:
        # Handle Ctrl+C gracefully
        print("\n📉 DYNAMIC Token Metrics Collector interrupted by user.")
        # The atexit handler will run automatically here
    except Exception as e_main:
        # Handle any unhandled exceptions in the main execution
        print(
            f"{Fore.RED}[FATAL ERROR DYNAMIC] Unhandled exception in main: {type(e_main).__name__} - {e_main}{Style.RESET_ALL}"
        )
        traceback.print_exc()
        # The atexit handler will run automatically here
    finally:
        # The 'finally' block in main_dynamic_monitor handles task cancellation before asyncio.run exits.
        # The atexit handler is a fallback for final cleanup, especially if the script exits abruptly.
        pass  # Cleanup handled by atexit and main's finally block
