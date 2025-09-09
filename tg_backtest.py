import asyncio
import csv
import datetime
import json
import logging
import os
import re
import urllib.parse
from collections import defaultdict

import matplotlib.pyplot as plt
import pytz
import requests
import telethon
from dotenv import load_dotenv
from matplotlib.patches import Patch
from telethon import TelegramClient

# --- SCRIPT CONFIGURATION ---
# Set LOG_LEVEL to logging.DEBUG temporarily to see raw Moralis responses and detailed process
LOG_LEVEL = logging.INFO
logging.basicConfig(
    level=LOG_LEVEL, format="%(asctime)s - %(levelname)s - [%(funcName)s] - %(message)s"
)

load_dotenv()
# Load API keys from settings.py or environment variables (.env)
try:
    from settings import MORALIS_API_KEY, TELEGRAM_API_HASH, TELEGRAM_API_ID

    logging.info("Loaded API keys from settings.py")
except ImportError:
    logging.info(
        "settings.py not found, attempting to load from environment variables."
    )
    TELEGRAM_API_ID = os.getenv("TELEGRAM_API_ID")
    TELEGRAM_API_HASH = os.getenv("TELEGRAM_API_HASH")
    MORALIS_API_KEY = os.getenv("MORALIS_API_KEY")


# Ensure API ID is an integer (handled in __main__ block for robustness)

OPTIMIZATION_PARAMS = {
    # Fixed TP levels (percentage profit above entry)
    "tp_levels": [0.75, 1.0, 1.5, 2.0, 2.5],
    # Initial Fixed SL levels (percentage loss below entry)
    "sl_levels": [0.15, 0.20, 0.25, 0.30, 0.50, 0.40],
    # Trailing Stop UP Parameters:
    # TS Up Activation Levels (percentage profit above entry to activate TS Up)
    "ts_up_activation_levels": [0.30, 0.50, 0.75],
    # TS Up Percentages (percentage drop from highest price to trigger exit)
    "ts_up_percentages": [0.15, 0.20, 0.25, 0.50, 0.40],
    # Trailing Stop DOWN Parameters:
    # TS Down Activation Levels (percentage loss below entry to activate TS Down)
    "ts_down_activation_levels": [
        0.20,
        0.30,
        0.50,
        0.75,
    ],  # Activate TS Down when price drops X% below entry
    # TS Down Percentages (percentage RECOVERY from lowest price to trigger exit)
    "ts_down_percentages": [
        0.30,
        0.50,
        0.75,
    ],  # Exit if price recovers Y% from the lowest point reached after activation
}

OHLCV_TIMEFRAME = "1s"  # Timeframe for OHLCV data (e.g., '10s', '1min')
OBSERVATION_WINDOW_MINUTES = 30  # Duration of the backtest simulation after entry

APPROX_TOTAL_SUPPLY = (
    1_000_000_000  # Used for approximating Market Cap if not found in message
)

# --- MORALIS API CONFIG ---
# Number of OHLCV candles to request per API call (max is often 1000). Used for both fetches.
MORALIS_OHLCV_FETCH_LIMIT = 900
# Define the window *before* the signal to look for historical price data (in seconds).
# Used as a fallback for entry price if MC not found in message.
ENTRY_PRICE_WINDOW_SECONDS = (
    60  # Look at the last X seconds BEFORE the signal for historical price fallback
)

# Maximum allowed delay between signal timestamp and the first OHLCV candle's timestamp
# *in the observation window* (data AFTER the signal) (in seconds)
# If the first candle AFTER the signal is more than this far after the signal,
# a warning is logged, as backtest results may be less reliable.
MAX_ALLOWED_OBSERVATION_DELAY_SECONDS = (
    100  # e.g., allow up to 2 minutes delay for the first candle AFTER signal
)


# --- CACHING CONFIG ---
CACHE_DIR = "ohlcv_cache"
# Ensure cache directory exists
if not os.path.exists(CACHE_DIR):
    os.makedirs(CACHE_DIR)
    logging.info(f"Created cache directory: {CACHE_DIR}")


SESSION_NAME = "telegram_multichannel_optimizer"
# Client instance is created here, but connection is in main
client = TelegramClient(SESSION_NAME, TELEGRAM_API_ID, TELEGRAM_API_HASH)

# --- FILTERING PARAMETERS ---
MIN_REQUIRED_WIN_RATE_PERCENT = (
    35.0  # Minimum win rate for a strategy to be considered "best"
)
MAX_ALLOWED_CONSECUTIVE_LOSSES = (
    5  # Maximum consecutive losses allowed for a "best" strategy
)
MIN_TRADES_FOR_FILTER = (
    2  # Minimum number of trades required for a strategy to be considered in filtering
)


# --- HELPER FUNCTIONS ---


async def fetch_telegram_messages(channel_name, limit=200):
    """Fetches messages from a given Telegram channel."""
    try:
        logging.info(
            f"fetch_telegram_messages: Attempting to get entity for channel: {channel_name}"
        )
        entity = await client.get_entity(channel_name)
        logging.info(
            f"fetch_telegram_messages: Successfully got entity for {channel_name} (ID: {entity.id}). Fetching messages..."
        )
        messages = await client.get_messages(entity, limit=limit)
        logging.info(
            f"fetch_telegram_messages: Fetched {len(messages)} messages from {channel_name}."
        )
        return messages
    except ValueError as e:
        logging.error(
            f"fetch_telegram_messages: Could not find the channel '{channel_name}'. Please check the name/username. Error: {e}"
        )
        return None
    except telethon.errors.rpcerrorlist.FloodWaitError as e:
        logging.error(
            f"fetch_telegram_messages: Telegram FloodWaitError: Waiting for {e.seconds} seconds."
        )
        await asyncio.sleep(e.seconds)
        return await fetch_telegram_messages(channel_name, limit)  # Retry after waiting
    except Exception as e:
        logging.error(
            f"fetch_telegram_messages: Error fetching messages from '{channel_name}': {e}",
            exc_info=True,
        )
        return None


def extract_contract_addresses(messages):
    """
    Extracts Solana-like addresses ending in 'pump' and their message timestamps,
    returning the message object along with the address and timestamp.
    """
    contract_addresses_with_messages = []
    processed_in_message = (
        set()
    )  # To avoid processing the same address multiple times in one message

    for message in messages:
        if message.text:
            # Clear the set for each new message
            processed_in_message.clear()
            # Regex to find typical Solana addresses ending in 'pump'
            regex_pattern = (
                r"\b([1-9A-HJ-NP-Za-km-z]{32,44}pump)\b"  # Added word boundaries \b
            )
            matches = re.finditer(regex_pattern, message.text, re.IGNORECASE)
            for match in matches:
                address = match.group(1)
                if address not in processed_in_message:
                    timestamp = (
                        message.date
                    )  # This is a datetime object (usually UTC-aware)
                    # Ensure timestamp is UTC-aware just in case (Telethon's message.date often is)
                    if timestamp.tzinfo is None:
                        timestamp = timestamp.replace(
                            tzinfo=pytz.utc
                        )  # Assume UTC if naive

                    # Return the message object itself along with address and timestamp
                    contract_addresses_with_messages.append(
                        (address, timestamp, message)
                    )
                    logging.info(
                        f"extract_contract_addresses: Found contract address: {address} in message ID {message.id} at {timestamp.isoformat()}"
                    )
                    processed_in_message.add(address)
    # Renamed return value for clarity
    return contract_addresses_with_messages


def fetch_pairs_from_moralis(token_address: str):
    """Fetches PumpSwap pair information for a given token address from Moralis."""
    url = f"https://solana-gateway.moralis.io/token/mainnet/{token_address}/pairs"
    headers = {"Accept": "application/json", "X-API-Key": MORALIS_API_KEY}
    try:
        logging.info(
            f"fetch_pairs_from_moralis: Fetching pairs for token {token_address}..."
        )
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        data = response.json()
        # Filter for PumpSwap pairs that are not marked as inactive
        pumpswap_pairs = [
            pair_info
            for pair_info in data.get("pairs", [])
            if pair_info.get("exchangeName") == "PumpSwap"
            and not pair_info.get("inactivePair", False)
        ]
        logging.info(
            f"fetch_pairs_from_moralis: Found {len(pumpswap_pairs)} active PumpSwap pairs for {token_address}."
        )
        return pumpswap_pairs
    except requests.exceptions.RequestException as e:
        logging.error(
            f"fetch_pairs_from_moralis: Error fetching pairs from Moralis for {token_address}: {e}"
        )
        return []
    except Exception as e:
        logging.error(
            f"fetch_pairs_from_moralis: Unexpected error processing Moralis pairs response for {token_address}: {e}",
            exc_info=True,
        )
        return []


def get_ohlcv_cache_filename(
    pair_address: str,
    from_date: datetime.datetime,
    to_date: datetime.datetime,
    timeframe: str,
):
    """Generates a unique filename for OHLCV cache based on datetime objects."""
    # Sanitize pair_address for filename safety
    safe_pair_address = pair_address.replace("/", "_").replace(":", "_")
    # Format dates to be filename safe (isoformat is standard and safe for filenames)
    from_str = from_date.strftime("%Y%m%d%H%M%S")
    to_str = to_date.strftime("%Y%m%d%H%M%S")
    # Include timeframe in filename
    return os.path.join(
        CACHE_DIR, f"{safe_pair_address}_{from_str}_{to_str}_{timeframe}.json"
    )


def fetch_ohlcv_data(
    pair_address: str,
    from_date: datetime.datetime,
    to_date: datetime.datetime,
    timeframe: str = "1min",
    limit: int | None = None,  # Added limit parameter with default None
):
    """
    Fetches OHLCV data from Moralis API for a given pair and time range, with caching.
    Requests timestamp in YYYY-MM-DDTHH:mm:ss format and includes currency=usd.
    Uses the provided limit or the global MORALIS_OHLCV_FETCH_LIMIT if limit is None.
    Includes verbose logging for debugging received data (at DEBUG level).
    """
    # Ensure datetime objects are UTC-aware before formatting
    if from_date.tzinfo is None:
        from_date = from_date.replace(tzinfo=pytz.utc)
    if to_date.tzinfo is None:
        to_date = to_date.replace(tzinfo=pytz.utc)

    if to_date < from_date:
        if from_date == to_date:
            logging.debug(
                "fetch_ohlcv_data: from_date equals to_date. Fetching data for a single point in time."
            )
        elif (from_date - to_date).total_seconds() <= 60:
            logging.debug(
                f"fetch_ohlcv_data: from_date is slightly after to_date (diff <= 60s). Proceeding with fetch."
            )
        else:
            logging.warning(
                "fetch_ohlcv_data: to_date is significantly before from_date. Returning None."
            )
            return None

    # Convert datetime objects to the requested string format for Moralis API (YYYY-MM-DDTHH:mm:ss)
    from_date_str = from_date.strftime("%Y-%m-%dT%H:%M:%S")  # Removed .000Z
    to_date_str = to_date.strftime("%Y-%m-%dT%H:%M:%S")  # Removed .000Z

    # Use a limit parameter based on input or global constant
    actual_limit = limit if limit is not None else MORALIS_OHLCV_FETCH_LIMIT

    # Cache filename uses the datetime objects, not the specific string format for API call
    cache_filename = get_ohlcv_cache_filename(
        pair_address, from_date, to_date, timeframe
    )

    # 1. Check cache first
    if os.path.exists(cache_filename):
        try:
            with open(cache_filename, "r", encoding="utf-8") as f:
                ohlcv_data = json.load(f)
            logging.info(
                f"fetch_ohlcv_data: Loaded OHLCV data from cache: {cache_filename}"
            )
            if isinstance(ohlcv_data, list):
                return ohlcv_data
            else:
                logging.warning(
                    f"fetch_ohlcv_data: Cached data format is incorrect for {cache_filename}. Re-fetching."
                )
                os.remove(cache_filename)
        except (IOError, json.JSONDecodeError) as e:
            logging.warning(
                f"fetch_ohlcv_data: Error loading OHLCV data from cache {cache_filename}: {e}. Re-fetching."
            )
            if os.path.exists(cache_filename):
                os.remove(cache_filename)

    # 2. If not in cache, fetch from API
    url = f"https://solana-gateway.moralis.io/token/mainnet/pairs/{pair_address}/ohlcv"
    headers = {"Accept": "application/json", "X-API-Key": MORALIS_API_KEY}
    params = {
        "timeframe": timeframe,
        "fromDate": from_date_str,  # Use the new format
        "toDate": to_date_str,  # Use the new format
        "currency": "usd",  # Explicitly requesting USD
        "limit": actual_limit,  # Use the determined limit
    }
    response = None  # Initialize response to None
    try:
        request_url = (
            requests.Request("GET", url, headers=headers, params=params).prepare().url
        )
        logging.info(
            f"fetch_ohlcv_data: Requesting OHLCV data from Moralis URL: {request_url}"
        )

        response = requests.get(url, headers=headers, params=params, timeout=30)
        response.raise_for_status()

        data = response.json()
        logging.debug(
            f"fetch_ohlcv_data: Raw Moralis response data: {json.dumps(data, indent=2)}"
        )

        ohlcv_result = data.get("result", data.get("data", data))

        if isinstance(ohlcv_result, list):
            logging.info(
                f"fetch_ohlcv_data: Successfully fetched {len(ohlcv_result)} OHLCV candles (requested limit: {actual_limit})."
            )
            # 3. Save to cache
            try:
                with open(cache_filename, "w", encoding="utf-8") as f:
                    json.dump(ohlcv_result, f, indent=4)
                logging.info(
                    f"fetch_ohlcv_data: Saved OHLCV data to cache: {cache_filename}"
                )
            except IOError as e:
                logging.error(
                    f"fetch_ohlcv_data: Error saving OHLCV data to cache {cache_filename}: {e}"
                )

            return ohlcv_result
        else:
            logging.warning(
                f"fetch_ohlcv_data: Moralis OHLCV response for {pair_address} did not contain a list 'result' or 'data'. Full response: {data}"
            )
            return None

    except requests.exceptions.Timeout:
        logging.error(f"fetch_ohlcv_data: Timeout fetching OHLCV for {pair_address}.")
        return None
    except requests.exceptions.RequestException as e:
        error_url = (
            response.request.url if response and response.request else request_url
        )
        logging.error(
            f"fetch_ohlcv_data: Error fetching OHLCV for {pair_address}: {e} for url: {error_url}"
        )
        return None
    except Exception as e:
        logging.error(
            f"fetch_ohlcv_data: Unexpected error processing OHLCV for {pair_address}: {e}",
            exc_info=True,
        )
        return None


# --- calculate_profits_basic ---
def calculate_profits_basic(
    ohlcv_data: list, purchase_price: float, tp_percentage: float, sl_percentage: float
):
    """
    Calculates profit/loss with a fixed Take Profit and Stop Loss.
    Ensures price formatting in trade_events uses sufficient precision (e.g., :.10f).

    Args:
        ohlcv_data: OHLCV data (observation window AFTER entry).
        purchase_price: The initial purchase price (determined from pre-signal data).
        tp_percentage: Take profit percentage relative to entry.
        sl_percentage: Stop loss percentage relative to entry.

    Returns:
        A tuple: (profit/loss percentage, reason for the outcome, trade_events)
    """
    if not ohlcv_data or purchase_price <= 0:
        # If no observation data or invalid purchase price, it's a zero PnL trade ending immediately
        return (
            0.0,
            "No Observation Data",
            [
                f"Trade skipped due to no observation data or invalid entry price ({purchase_price:.10f})"
            ],
        )

    take_profit_price = purchase_price * (1 + tp_percentage)
    stop_loss_price = purchase_price * (1 - sl_percentage)
    trade_events = []

    # Loop through candles in the observation window
    for candle in ohlcv_data:
        try:
            high = float(candle.get("high", 0))
            low = float(candle.get("low", 0))
        except (ValueError, TypeError):
            logging.warning(
                f"calculate_profits_basic: Skipping malformed candle data: {candle}"
            )
            continue

        if high == 0 and low == 0:  # Skip flat candles
            continue

        # Check exit conditions using candle high/low
        if high >= take_profit_price:
            # *** Ensure :.10f formatting here for prices ***
            trade_events.append(
                f"Take Profit hit at {tp_percentage * 100:.2f}% profit ({take_profit_price:.10f})"
            )
            return tp_percentage * 100, "Take Profit", trade_events
        if low <= stop_loss_price:
            # *** Ensure :.10f formatting here for prices ***
            trade_events.append(
                f"Stop Loss hit at {sl_percentage * 100:.2f}% loss ({stop_loss_price:.10f})"
            )
            return -sl_percentage * 100, "Stop Loss", trade_events

    # If the loop finishes, the trade ended at the end of the observation window
    try:
        last_close_price = float(ohlcv_data[-1].get("close", purchase_price))
    except (ValueError, TypeError, IndexError):
        logging.warning(
            "calculate_profits_basic: Could not get last close price. Using purchase price for End of Window PnL."
        )
        last_close_price = purchase_price

    total_profit = ((last_close_price / purchase_price) - 1) * 100
    # *** Ensure :.10f formatting here for prices ***
    trade_events.append(f"End of Window. Sold remaining at {last_close_price:.10f}")
    return total_profit, "End of Window", trade_events


# --- calculate_profits_advanced ---
def calculate_profits_advanced(
    ohlcv_data: list,
    purchase_price: float,
    tp_percentage: float,
    sl_percentage: float,
    ts_up_activation_percentage: float,
    ts_up_percentage: float,
    ts_down_activation_percentage: float,
    ts_down_percentage: float,
):
    """
    Calculates profit/loss with fixed TP, initial fixed SL, Trailing Stop Up, Trailing Stop Down.
    Ensures price formatting in trade_events uses sufficient precision (e.g., :.10f).

     Args:
        ohlcv_data: OHLCV data (observation window AFTER entry).
        purchase_price: The initial purchase price (determined from pre-signal data).
        tp_percentage: Fixed take profit percentage relative to entry.
        sl_percentage: Initial fixed stop loss percentage relative to entry.
        ts_up_activation_percentage: Percentage profit above entry to activate TS Up.
        ts_up_percentage: Percentage drop from the highest price reached to trigger TS Up.
        ts_down_activation_percentage: Percentage loss below entry to activate TS Down.
        ts_down_percentage: Percentage recovery from the lowest price reached to trigger TS Down.

    Returns:
        A tuple: (profit/loss percentage, reason for the outcome, trade_events)
    """
    if not ohlcv_data or purchase_price <= 0:
        # If no observation data or invalid purchase price, it's a zero PnL trade ending immediately
        return (
            0.0,
            "No Observation Data",
            [
                f"Trade skipped due to no observation data or invalid entry price ({purchase_price:.10f})"
            ],
        )

    total_profit = 0.0
    trade_events = []

    initial_stop_loss_price = purchase_price * (1 - sl_percentage)
    take_profit_price = purchase_price * (1 + tp_percentage)
    ts_up_activation_price = purchase_price * (1 + ts_up_activation_percentage)
    ts_down_activation_price = purchase_price * (1 - ts_down_activation_percentage)

    current_trailing_stop_up_price = (
        initial_stop_loss_price  # TS Up starts at initial SL level (can be adjusted)
    )
    highest_price_reached = (
        purchase_price  # Track highest price *after entry* for TS Up
    )

    ts_down_active = False
    lowest_price_reached_since_ts_down_activation = float("inf")

    ts_up_active = False  # Flag to indicate if TS Up is active

    # Simulate trade candle by candle in the observation window
    for i, candle in enumerate(ohlcv_data):
        try:
            # Ensure prices are treated as floats
            high = float(candle.get("high", 0))
            low = float(candle.get("low", 0))
            # close = float(candle.get("close", 0)) # Close is not strictly needed for exits
        except (ValueError, TypeError):
            logging.warning(
                f"calculate_profits_advanced: Skipping malformed candle data at index {i}: {candle}"
            )
            continue  # Skip this candle if data is bad

        if high == 0 and low == 0:  # Skip entirely flat candles
            continue

        # --- Update Trailing Stop prices ---
        # Always update highest/lowest reached *before* checking stops based on current candle
        highest_price_reached = max(highest_price_reached, high)
        # Update lowest price only if TS Down is active
        if ts_down_active:
            lowest_price_reached_since_ts_down_activation = min(
                lowest_price_reached_since_ts_down_activation, low
            )

        # Update Trailing Stop Up price if active
        if ts_up_active:
            # The TS Up price trails at TS_Up_Percentage below the highest price reached *since entry*
            new_ts_up_price = highest_price_reached * (1 - ts_up_percentage)
            # The trailing stop only moves *up* or stays flat.
            # It also cannot drop below the initial stop loss *after* activation.
            current_trailing_stop_up_price = max(
                current_trailing_stop_up_price,  # Don't let it drop from its current level
                new_ts_up_price,
                initial_stop_loss_price,  # Make sure it's always >= initial SL if activated above it
            )

        # --- Check for Exits (Order matters - typically Fixed SL/TP first, then Trailing) ---

        # 1. Check Initial Stop Loss (only if TS Down is NOT active)
        # If TS Down is active, its recovery logic handles dropping below the initial SL point.
        if not ts_down_active and low <= initial_stop_loss_price:
            total_profit = (
                (initial_stop_loss_price - purchase_price) / purchase_price * 100
            )
            # *** Ensure :.10f formatting here for prices ***
            trade_events.append(
                f"Initial Stop Loss hit at {sl_percentage * 100:.2f}% loss ({initial_stop_loss_price:.10f})"
            )
            return total_profit, "Stop Loss", trade_events

        # 2. Check Fixed Take Profit
        if high >= take_profit_price:
            # Assuming hitting TP exits the full position
            total_profit = tp_percentage * 100
            # *** Ensure :.10f formatting here for prices ***
            trade_events.append(
                f"Take Profit hit at {tp_percentage * 100:.2f}% profit ({take_profit_price:.10f})"
            )
            return total_profit, "Take Profit", trade_events

        # 3. Check Trailing Stop Up Hit (if TS Up is active)
        # Check if the low price hit or dropped below the current trailing stop up price
        if ts_up_active and low <= current_trailing_stop_up_price:
            # The exit price is the trailing stop price
            exit_price = current_trailing_stop_up_price
            total_profit = (exit_price - purchase_price) / purchase_price * 100
            # *** Ensure :.10f formatting here for prices ***
            trade_events.append(
                f"Trailing Stop Up hit at {total_profit:.2f}% profit/loss ({exit_price:.10f}). Trailed {ts_up_percentage * 100:.2f}% from highest ({highest_price_reached:.10f})."
            )
            return total_profit, "Trailing Stop Up", trade_events

        # 4. Check Trailing Stop Down Hit (if TS Down is active)
        # Calculate the exit price based on the lowest point reached *after* activation
        if ts_down_active:
            ts_down_exit_price = lowest_price_reached_since_ts_down_activation * (
                1 + ts_down_percentage
            )
            # Check if the high price hit or exceeded the TS Down exit price (indicating a recovery)
            if high >= ts_down_exit_price:
                exit_price = ts_down_exit_price
                total_profit = (exit_price - purchase_price) / purchase_price * 100
                # *** Ensure :.10f formatting here for prices ***
                trade_events.append(
                    f"Trailing Stop Down hit at {total_profit:.2f}% profit/loss ({exit_price:.10f}). Recovered {ts_down_percentage * 100:.2f}% from lowest ({lowest_price_reached_since_ts_down_activation:.10f})."
                )
                return total_profit, "Trailing Stop Down", trade_events

        # --- Check for Trailing Stop Activations ---
        # Check for activations *after* checking for immediate exits in the same candle

        # Activate Trailing Stop Up if price hits activation level and it's not active
        # Ensure TS Up activates only if the price is currently above the initial SL
        if (
            not ts_up_active
            and high >= ts_up_activation_price
            and high
            > initial_stop_loss_price  # Only activate TS Up if price is above initial SL
        ):
            ts_up_active = True
            # When activated, the initial trailing stop price for TS Up is set relative to the activation price
            initial_ts_up_price_on_activation = ts_up_activation_price * (
                1 - ts_up_percentage
            )
            current_trailing_stop_up_price = max(
                initial_stop_loss_price,  # Don't let it activate below initial SL
                initial_ts_up_price_on_activation,
            )
            # *** Ensure :.10f formatting here for prices ***
            trade_events.append(
                f"Trailing Stop Up activated at {ts_up_activation_percentage * 100:.2f}% profit ({ts_up_activation_price:.10f}). Initial TS Up price set to {current_trailing_stop_up_price:.10f} ({ts_up_percentage * 100:.2f}% below activation price). Highest was {highest_price_reached:.10f}"
            )

        # Activate Trailing Stop Down if price drops to activation level and it's not active
        # Ensure TS Down activates only if the price is currently below the entry
        if (
            not ts_down_active
            and low <= ts_down_activation_price
            and low < purchase_price
        ):
            ts_down_active = True
            # When activated, the initial lowest price is the low of the current candle (or the activation price itself)
            lowest_price_reached_since_ts_down_activation = min(
                low,
                ts_down_activation_price,  # Use the lowest point reached in this candle, or the activation price
            )
            # *** Ensure :.10f formatting here for prices ***
            trade_events.append(
                f"Trailing Stop Down activated at {ts_down_activation_percentage * 100:.2f}% loss ({ts_down_activation_price:.10f}). Initial lowest price set to {lowest_price_reached_since_ts_down_activation:.10f}. TS Down exit price is lowest * (1 + {ts_down_percentage*100:.2f}%)."
            )

    # --- End of Window ---
    # If the loop finishes without triggering any stop or profit
    try:
        last_close_price = float(ohlcv_data[-1].get("close", purchase_price))
    except (ValueError, TypeError, IndexError):
        logging.warning(
            "calculate_profits_advanced: Could not get last close price. Using purchase price for End of Window PnL."
        )
        last_close_price = purchase_price

    total_profit = (last_close_price - purchase_price) / purchase_price * 100
    # *** Ensure :.10f formatting here for prices ***
    trade_events.append(f"End of Window. Sold remaining at {last_close_price:.10f}")
    return total_profit, "End of Window", trade_events


def meets_filter_criteria(
    results_dict,
    min_win_rate,
    max_consec_losses,
    min_trades,
):
    """Checks if a strategy's aggregated results meet the filtering criteria."""
    if results_dict is None or results_dict.get("trades", 0) < min_trades:
        return False

    win_rate = results_dict.get("win_rate_percent", 0)
    consec_losses = results_dict.get("max_consecutive_losses_ever")
    if consec_losses is None or not isinstance(consec_losses, (int, float)):
        consec_losses = float("inf")

    return win_rate >= min_win_rate and consec_losses <= max_consec_losses


# --- MAIN APPLICATION LOGIC ---

# Make sure this dictionary is defined globally before the main function
OHLCV_TIMEFRAME_TO_SECONDS = {
    "10s": 10,
    "30s": 30,
    "1min": 60,
    "2min": 120,
    "3min": 180,
    "5min": 300,
    "10min": 600,
    "15min": 900,
    "30min": 1800,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}


async def main():
    """
    Main function to fetch signals, backtest strategies, report results, plot, and export data.
    Prioritizes MC extraction from message for entry price, falls back to historical data.
    """
    best_strategies_per_channel = {}
    all_channels_signals_details = {}

    try:
        logging.info("Connecting to Telegram...")
        await client.connect()
        if not await client.is_user_authorized():
            logging.info("Client not authorized. Signing in...")
            phone_input = input("Phone number: ")
            await client.send_code_request(phone_input)
            try:
                await client.sign_in(phone=phone_input, code=input("Telegram code: "))
            except telethon.errors.SessionPasswordNeededError:
                await client.sign_in(password=input("2FA password: "))
            logging.info("Signed in successfully!")
        else:
            logging.info("Client already authorized.")

        channels_input_str = input(f"Enter Telegram channel names, comma-separated: ")
        target_channel_names = [
            name.strip() for name in channels_input_str.split(",") if name.strip()
        ]
        if not target_channel_names:
            logging.error("No channels specified. Exiting.")
            return

        messages_limit_input = input(f"Messages per channel (default 100)? ")
        messages_limit = int(messages_limit_input) if messages_limit_input else 100
        api_call_delay = 0.33  # Delay between Moralis API calls

        # Define parameter lists for iteration from global OPTIMIZATION_PARAMS
        tp_levels = OPTIMIZATION_PARAMS.get("tp_levels", [])
        sl_levels = OPTIMIZATION_PARAMS.get("sl_levels", [])
        ts_up_act_levels = OPTIMIZATION_PARAMS.get("ts_up_activation_levels", [])
        ts_up_pcts = OPTIMIZATION_PARAMS.get("ts_up_percentages", [])
        ts_down_act_levels = OPTIMIZATION_PARAMS.get("ts_down_activation_levels", [])
        ts_down_pcts = OPTIMIZATION_PARAMS.get("ts_down_percentages", [])

        # Determine which types of strategies to backtest based on non-empty TS parameter lists
        using_ts_up_optim = (
            ts_up_act_levels is not None
            and isinstance(ts_up_act_levels, list)
            and len(ts_up_act_levels) > 0
            and ts_up_pcts is not None
            and isinstance(ts_up_pcts, list)
            and len(ts_up_pcts) > 0
        )
        using_ts_down_optim = (
            ts_down_act_levels is not None
            and isinstance(ts_down_act_levels, list)
            and len(ts_down_act_levels) > 0
            and ts_down_pcts is not None
            and isinstance(ts_down_pcts, list)
            and len(ts_down_pcts) > 0
        )

        # Validation for TP/SL already handled in __main__ block, but good to check here too defensively
        if not tp_levels or not sl_levels:
            logging.critical(
                "CRITICAL: TP or SL levels are not defined or empty. Exiting."
            )
            return

        # Log which strategy types will be tested
        if using_ts_up_optim and using_ts_down_optim:
            logging.info(
                "Backtesting strategies with Fixed TP/SL, Trailing Stop Up, AND Trailing Stop Down variations."
            )
        elif using_ts_up_optim:
            logging.info(
                "Backtesting strategies with Fixed TP/SL AND Trailing Stop Up variations."
            )
        elif using_ts_down_optim:
            logging.info(
                "Backtesting strategies with Fixed TP/SL AND Trailing Stop Down variations."
            )
        else:
            logging.info("Backtesting strategies with only Fixed TP/SL.")

        # Log optimization ranges for TS parameters if they are used
        if using_ts_up_optim:
            logging.info(
                f"TS Up Optimization Ranges: Activation Levels: {[lvl*100 for lvl in ts_up_act_levels]}%, Percentages: {[pct*100 for pct in ts_up_pcts]}%"
            )
        if using_ts_down_optim:
            logging.info(
                f"TS Down Optimization Ranges: Activation Levels (Loss %): {[lvl*100 for lvl in ts_down_act_levels]}%, Percentages (Recovery %): {[pct*100 for pct in ts_down_pcts]}%"
            )

        for current_channel_name in target_channel_names:
            logging.info(f"\n===== PROCESSING CHANNEL: {current_channel_name} =====")
            optimization_results_current_channel = {}
            all_signals_data_current_channel = []

            messages = await fetch_telegram_messages(
                current_channel_name, limit=messages_limit
            )
            if not messages:
                logging.warning(
                    f"No messages fetched for channel: {current_channel_name}. Skipping."
                )
                all_channels_signals_details[current_channel_name] = []
                continue

            # Returns (address, timestamp, message) now
            extracted_data = extract_contract_addresses(messages)
            if not extracted_data:
                logging.warning(
                    f"No 'pump' token addresses found in messages from channel: {current_channel_name}. Skipping."
                )
                all_channels_signals_details[current_channel_name] = []
                continue

            num_total_signals_for_channel = len(extracted_data)
            # Loop receives the message object as well
            for processed_signals_count, (
                token_ca,
                call_timestamp,
                message,  # <--- The message object is now available here
            ) in enumerate(extracted_data, 1):
                logging.info(
                    f"\nSignal {processed_signals_count}/{num_total_signals_for_channel} from {current_channel_name}: {token_ca} at {call_timestamp.isoformat()}"
                )
                # Initialize signal data. Strategy outcomes will be added to this dict later.
                signal_base_data = {
                    "channel_name": current_channel_name,
                    "token_ca": token_ca,
                    "call_timestamp": call_timestamp.isoformat(),
                    "error_message": None,
                    "strategy_outcomes": {},  # This will hold outcomes for each strategy for this signal
                    "purchase_price": None,  # This will be the determined entry price
                    "approximated_mc_at_call": None,  # Stores the MC value derived
                    "pair_address": None,
                    "ohlcv_fetched_successfully": False,  # Refers to observation window fetch status
                    "num_candles_fetched": 0,  # Refers to observation window candles count
                    "first_obs_candle_timestamp": None,  # Timestamp of first candle in observation window
                    "first_obs_candle_open": None,  # Open price of first candle in observation window
                    "entry_candle_timestamp": None,  # Timestamp of candle/point used for entry price
                    "entry_candle_price_used": None,  # Price value actually used for calculations
                    "mc_extracted_from_message": False,  # New: Did we extract MC from message?
                    "raw_mc_text_in_message": None,  # New: Raw text string of MC found in message
                    "entry_price_source": "Undetermined",  # New: Source of the entry price
                    "first_candle_raw": None,  # Store raw first observation candle for debugging
                }
                # Add this signal's base data to the channel's list. Strategy outcomes will populate its 'strategy_outcomes' key later.
                all_signals_data_current_channel.append(signal_base_data)

                # Ensure call_timestamp is UTC-aware for calculations
                if call_timestamp.tzinfo is None:
                    call_timestamp = call_timestamp.replace(tzinfo=pytz.utc)

                pumpswap_pairs = fetch_pairs_from_moralis(token_ca)
                await asyncio.sleep(api_call_delay)
                if not pumpswap_pairs:
                    signal_base_data["error_message"] = (
                        "No active PumpSwap pairs found on Moralis"
                    )
                    logging.warning(
                        f"Skipping backtest for signal {processed_signals_count} ({token_ca}): {signal_base_data['error_message']}"
                    )
                    continue  # Skip processing this signal further

                selected_pair_info = pumpswap_pairs[0]
                pair_address = selected_pair_info["pairAddress"]
                signal_base_data["pair_address"] = pair_address

                # --- New Logic: Determine Entry Price - Prioritize Message MC ---
                purchase_price = None  # This will hold the final entry price
                entry_candle_timestamp = (
                    None  # Timestamp associated with the entry price point/candle
                )
                entry_candle_price_used = (
                    None  # Price value actually used for calculations
                )
                approximated_mc_at_call = (
                    None  # MC value derived at the time of the signal
                )
                entry_price_source = "Undetermined"

                # Attempt to extract MC from message text
                extracted_mc = None
                raw_mc_text = None
                # Updated regex to handle commas in numbers and make the scale optional
                # It captures the number part allowing commas and decimals, and the optional K/M scale
                mc_regex = r"(?i)(?:\$?\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?)([KkMm]?)\s*(?:mc|market\s*cap|marketcap)|\b(?:mc|market\s*cap|marketcap)\b\s*[:\s]*\$?\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?)([KkMm]?))"
                mc_match = re.search(mc_regex, message.text, re.IGNORECASE)

                if mc_match:
                    raw_match_text = mc_match.group(0).strip()
                    number_str = mc_match.group(
                        1
                    )  # Captured number string (might contain commas)
                    scale_char_match = mc_match.group(
                        2
                    )  # Captured scale char (might be None)

                    try:
                        # Clean the number string by removing commas
                        cleaned_number_str = number_str.replace(",", "")
                        number_val = float(
                            cleaned_number_str
                        )  # Convert cleaned string to float

                        mc_value = number_val  # Start with the raw number value
                        scale_char = None

                        # If a scale character was matched, apply the multiplier
                        if scale_char_match:
                            scale_char = scale_char_match.lower()
                            if scale_char == "k":
                                mc_value = number_val * 1000
                            elif scale_char == "m":
                                mc_value = number_val * 1000000
                            # Add 'b' for billion if needed in the future?
                            # elif scale_char == 'b':
                            #     mc_value = number_val * 1_000_000_000

                        extracted_mc = mc_value  # This is the final MC value extracted

                        if extracted_mc is not None and extracted_mc > 0:
                            signal_base_data["mc_extracted_from_message"] = True
                            signal_base_data["raw_mc_text_in_message"] = raw_match_text
                            logging.info(
                                f"Signal {processed_signals_count} - Extracted MC from message: '{raw_match_text}' -> {extracted_mc:.2f}"
                            )
                            # Use extracted MC to calculate purchase price
                            if (
                                APPROX_TOTAL_SUPPLY is not None
                                and APPROX_TOTAL_SUPPLY > 0
                            ):
                                purchase_price = extracted_mc / APPROX_TOTAL_SUPPLY
                                approximated_mc_at_call = (
                                    extracted_mc  # Store the extracted MC
                                )
                                entry_price_source = "Message MC"
                                # Use signal timestamp as the effective entry time representation
                                entry_candle_timestamp = (
                                    call_timestamp.isoformat()
                                )  # Use ISO string for storage
                                entry_candle_price_used = (
                                    purchase_price  # Store the calculated price
                                )

                                if purchase_price <= 0:
                                    logging.warning(
                                        f"Signal {processed_signals_count} - Calculated price from extracted MC ({extracted_mc:.2f}) and supply ({APPROX_TOTAL_SUPPLY}) was <= 0 ({purchase_price:.10f}). Will attempt historical data fallback."
                                    )
                                    # Reset to None so fallback triggers
                                    purchase_price = None
                                    approximated_mc_at_call = (
                                        None  # Clear the MC value if price calc failed
                                    )
                                    entry_price_source = (
                                        "Undetermined"  # Will be set to fallback later
                                    )
                                    entry_candle_timestamp = None
                                    entry_candle_price_used = None

                            else:
                                logging.warning(
                                    f"Signal {processed_signals_count} - APPROX_TOTAL_SUPPLY is not set or is 0. Cannot calculate price from message MC. Will attempt historical data fallback."
                                )
                                extracted_mc = None  # Ensure fallback path is taken

                        else:
                            extracted_mc = None  # Discard if parsed value <= 0 or calculation failed
                            logging.warning(
                                f"Signal {processed_signals_count} - Extracted MC value ({mc_value}) was invalid (<= 0) after parsing '{number_str}' with scale '{scale_char_match}'. Discarding and attempting historical data fallback."
                            )

                    except ValueError:
                        logging.warning(
                            f"Signal {processed_signals_count} - Failed to convert cleaned MC number '{cleaned_number_str}' to float from raw text '{raw_match_text}'. Attempting historical data fallback."
                        )
                        extracted_mc = None  # Ensure fallback path is taken
                    except Exception as e:
                        logging.warning(
                            f"Signal {processed_signals_count} - Unexpected error during MC extraction or price calculation from message: {e}. Attempting historical data fallback."
                        )
                        extracted_mc = None  # Ensure fallback path is taken

                else:
                    logging.info(
                        f"Signal {processed_signals_count} - No Market Cap found in message text using regex."
                    )

                # --- Fallback: If price wasn't determined successfully from message MC, use historical data ---
                if purchase_price is None or purchase_price <= 0:

                    # --- Fetch OHLCV data *before* the signal for entry price ---
                    # Set the end time to be slightly *after* the signal, but only look at candles *starting* before or at the signal
                    # This helps capture a candle whose interval might end just after the signal but represents the price at the signal.
                    entry_ohlcv_from = call_timestamp - datetime.timedelta(
                        seconds=ENTRY_PRICE_WINDOW_SECONDS
                    )
                    # We need data up to or slightly past the signal timestamp to find the *last* candle whose interval includes the signal time.
                    # Moralis timestamps are start-of-candle. If signal is at 10:01:05, and using 1min candles (10:01:00 - 10:01:59),
                    # we need to fetch up to 10:02:00 or slightly after to ensure the 10:01:00 candle is included if it's the last one.
                    # Use OHLCV_TIMEFRAME_TO_SECONDS for timeframe duration lookup
                    timeframe_duration_seconds = OHLCV_TIMEFRAME_TO_SECONDS.get(
                        OHLCV_TIMEFRAME, 60
                    )
                    entry_ohlcv_to = call_timestamp + datetime.timedelta(
                        seconds=timeframe_duration_seconds * 1.5
                    )  # Fetch slightly past signal based on timeframe duration

                    logging.info(
                        f"Signal {processed_signals_count} - Falling back to fetching historical data ({ENTRY_PRICE_WINDOW_SECONDS}s window before signal) for entry price..."
                    )
                    # Fetch a few candles in the window before and slightly after the signal. Limit could be small.
                    entry_ohlcv_candles = fetch_ohlcv_data(
                        pair_address,
                        entry_ohlcv_from,
                        entry_ohlcv_to,
                        OHLCV_TIMEFRAME,
                        limit=20,  # Fetch a few candles around the signal time
                    )
                    await asyncio.sleep(api_call_delay)  # Delay after this fetch

                    if not entry_ohlcv_candles:
                        error_msg = f"No OHLCV data fetched for the window around the signal timestamp for historical entry price fallback."
                        signal_base_data["error_message"] = error_msg
                        logging.warning(
                            f"Skipping backtest for signal {processed_signals_count}: {error_msg}"
                        )
                        continue  # Cannot backtest without a valid entry price

                    try:
                        # Find the latest candle whose *timestamp (start of interval)* is <= signal_timestamp
                        # Sort candles by timestamp ascending
                        sorted_entry_candles = sorted(
                            entry_ohlcv_candles,
                            key=lambda c: datetime.datetime.strptime(
                                c.get("timestamp", "1970-01-01T00:00:00.000Z"),
                                "%Y-%m-%dT%H:%M:%S.000Z",
                            ).replace(tzinfo=pytz.utc),
                        )

                        latest_valid_entry_candle = None
                        for candle in reversed(
                            sorted_entry_candles
                        ):  # Iterate backwards to find the latest
                            candle_timestamp_str = candle.get("timestamp")
                            if (
                                not isinstance(candle_timestamp_str, str)
                                or not candle_timestamp_str
                            ):
                                logging.warning(
                                    f"Signal {processed_signals_count} - Skipping entry candidate candle with invalid timestamp: {candle}"
                                )
                                continue
                            candle_datetime = datetime.datetime.strptime(
                                candle_timestamp_str, "%Y-%m-%dT%H:%M:%S.000Z"
                            ).replace(tzinfo=pytz.utc)

                            # Check if the candle START time is at or before the signal timestamp
                            if candle_datetime <= call_timestamp:
                                latest_valid_entry_candle = candle
                                break  # Found the latest candle whose interval starts <= signal time

                        if not latest_valid_entry_candle:
                            error_msg = f"No candle found in the historical window with timestamp <= signal timestamp for historical entry price fallback."
                            signal_base_data["error_message"] = error_msg
                            logging.warning(
                                f"Skipping backtest for signal {processed_signals_count}: {error_msg}"
                            )
                            continue  # Cannot backtest without an entry price

                        # Use the latest valid candle's close price as the purchase price
                        purchase_price = float(
                            latest_valid_entry_candle.get("close", 0)
                        )  # Use CLOSE price for entry
                        entry_candle_timestamp = latest_valid_entry_candle.get(
                            "timestamp"
                        )  # Use the candle's timestamp (ISO string)
                        entry_candle_price_used = (
                            purchase_price  # Store the price value used
                        )
                        entry_price_source = "Historical Data (Fallback)"

                        # Calculate approximated MC based on this historical price
                        if APPROX_TOTAL_SUPPLY is not None and APPROX_TOTAL_SUPPLY > 0:
                            approximated_mc_at_call = (
                                purchase_price * APPROX_TOTAL_SUPPLY
                            )
                            logging.info(
                                f"Signal {processed_signals_count} - Calculated approximated MC from historical price: {approximated_mc_at_call:.2f}"
                            )
                        else:
                            logging.warning(
                                f"Signal {processed_signals_count} - APPROX_TOTAL_SUPPLY is not set or is 0. Cannot calculate approximated MC from historical price."
                            )
                            approximated_mc_at_call = None

                        # Basic validation for the determined purchase price
                        if purchase_price <= 0:
                            error_msg = f"Determined historical entry price ({purchase_price:.10f}) from latest pre-signal candle ({entry_candle_timestamp}) is invalid (<= 0)."
                            signal_base_data["error_message"] = error_msg
                            logging.warning(
                                f"Skipping backtest for signal {processed_signals_count}: {error_msg}"
                            )
                            continue  # Cannot backtest with invalid entry price

                        logging.info(
                            f"Signal {processed_signals_count} - Using historical entry price: {purchase_price:.10f} (from candle @ {entry_candle_timestamp})"
                        )

                    except (
                        Exception
                    ) as e:  # Catch any errors during parsing or price determination for fallback entry
                        error_msg = f"Error determining historical entry price from pre-signal data: {e}"
                        signal_base_data["error_message"] = error_msg
                        logging.warning(
                            f"Skipping backtest for signal {processed_signals_count}: {error_msg}"
                        )
                        continue  # Skip backtesting for this signal

                # --- Store determined entry details in signal_base_data ---
                # If we reach here, purchase_price is set and is > 0.
                signal_base_data["purchase_price"] = purchase_price
                signal_base_data["entry_candle_timestamp"] = entry_candle_timestamp
                signal_base_data["entry_candle_price_used"] = entry_candle_price_used
                signal_base_data["entry_price_source"] = entry_price_source
                # This will hold the extracted MC or the calculated MC from historical price
                signal_base_data["approximated_mc_at_call"] = approximated_mc_at_call

                # --- Step 2: Fetch OHLCV data *after* the signal for observation window ---
                # Start observation window just after the signal timestamp
                observation_ohlcv_from = call_timestamp
                observation_ohlcv_to = call_timestamp + datetime.timedelta(
                    minutes=OBSERVATION_WINDOW_MINUTES
                )

                logging.info(
                    f"Signal {processed_signals_count} - Fetching observation window data ({OBSERVATION_WINDOW_MINUTES}m after signal)..."
                )
                observation_ohlcv_candles = fetch_ohlcv_data(
                    pair_address,
                    observation_ohlcv_from,
                    observation_ohlcv_to,
                    OHLCV_TIMEFRAME,
                    limit=MORALIS_OHLCV_FETCH_LIMIT,
                )
                # No delay here, as the delay was after the entry price fetch

                valid_observation_candles = (
                    []
                )  # List to hold candles actually used for backtest simulation

                if not observation_ohlcv_candles:
                    error_msg = f"No {OHLCV_TIMEFRAME} OHLCV data fetched for the {OBSERVATION_WINDOW_MINUTES}m observation window starting at signal time."
                    # Log this as an error; the backtest simulation cannot run, PnL will be 0.
                    if signal_base_data["error_message"] is None:
                        signal_base_data["error_message"] = error_msg
                    else:
                        signal_base_data["error_message"] += (
                            " | Simulation Error: " + error_msg
                        )

                    logging.warning(
                        f"Signal {processed_signals_count} backtested with 0 PnL due to no observation data: {error_msg}"
                    )
                    signal_base_data["ohlcv_fetched_successfully"] = False
                    # valid_observation_candles remains []

                else:
                    # --- Check: Verify first candle timestamp in observation data is NOT too delayed ---
                    # We need the *first* candle that represents the price movement *after* the signal.
                    # This is typically the first candle whose start time is >= the signal timestamp.
                    # However, Moralis often returns candles whose timestamp is slightly *before* the 'fromDate' if that candle's interval overlaps.
                    # It's safer to use the first candle returned as the start of the observation period for the simulation,
                    # but validate its start timestamp against the signal timestamp.

                    first_obs_candle = observation_ohlcv_candles[0]
                    # Store raw first obs candle for debugging in CSV
                    signal_base_data["first_candle_raw"] = first_obs_candle

                    first_obs_candle_timestamp_str = first_obs_candle.get("timestamp")

                    # Log the first observation candle details
                    logging.info(
                        f"Signal {processed_signals_count} - First OHLCV candle in OBSERVATION window data: Timestamp={first_obs_candle_timestamp_str}, "
                        f"Open={float(first_obs_candle.get('open', 0)):.10f}, "
                        f"High={float(first_obs_candle.get('high', 0)):.10f}, "
                        f"Low={float(first_obs_candle.get('low', 0)):.10f}, "
                        f"Close={float(first_obs_candle.get('close', 0)):.10f}"
                    )

                    try:
                        # Check for missing or invalid timestamp string before parsing
                        if (
                            not isinstance(first_obs_candle_timestamp_str, str)
                            or not first_obs_candle_timestamp_str
                        ):
                            raise ValueError(
                                "First observation candle has missing or invalid timestamp string."
                            )

                        first_obs_candle_datetime = datetime.datetime.strptime(
                            first_obs_candle_timestamp_str, "%Y-%m-%dT%H:%M:%S.000Z"
                        ).replace(tzinfo=pytz.utc)
                        # Calculate time difference from the signal timestamp to the *start* of the first candle
                        time_difference_obs = first_obs_candle_datetime - call_timestamp

                        # The backtest simulation will run using `observation_ohlcv_candles`.
                        # A delay warning is logged if the *first* candle's timestamp is significantly *after* the signal.
                        if (
                            time_difference_obs.total_seconds()
                            > MAX_ALLOWED_OBSERVATION_DELAY_SECONDS
                        ):
                            # Calculate the end time of the candle to give a clearer picture
                            # Need to get timeframe duration in seconds
                            timeframe_seconds = OHLCV_TIMEFRAME_TO_SECONDS.get(
                                OHLCV_TIMEFRAME, 60
                            )
                            # Calculate end time of the first candle
                            first_obs_candle_end_datetime = (
                                first_obs_candle_datetime
                                + datetime.timedelta(seconds=timeframe_seconds)
                            )  # Approx end time

                            error_msg = (
                                f"First OHLCV candle in observation data starts ({first_obs_candle_timestamp_str}) "
                                f"which is > {MAX_ALLOWED_OBSERVATION_DELAY_SECONDS}s after signal timestamp ({call_timestamp.isoformat()}). "
                                f"Delay: {time_difference_obs.total_seconds():.1f}s. "
                                f"Simulation will start from this delayed candle ({first_obs_candle_timestamp_str}). Results may be less reliable."
                            )
                            # Log this as a warning; the backtest will still run with the available data.
                            if signal_base_data["error_message"] is None:
                                signal_base_data["error_message"] = (
                                    "Observation data warning: " + error_msg
                                )
                            else:
                                signal_base_data["error_message"] += (
                                    " | Observation data warning: " + error_msg
                                )
                            logging.warning(
                                f"Signal {processed_signals_count} backtest warning: {error_msg}"
                            )
                            # Continue with backtest using the fetched (delayed) data

                        valid_observation_candles = observation_ohlcv_candles  # Use the fetched data for backtest simulation
                        signal_base_data["num_candles_fetched"] = len(
                            valid_observation_candles
                        )
                        signal_base_data["first_obs_candle_timestamp"] = (
                            first_obs_candle_timestamp_str
                        )
                        # Safely get and convert the open price, default to 0 if missing or invalid
                        signal_base_data["first_obs_candle_open"] = (
                            float(first_obs_candle.get("open", 0))
                            if first_obs_candle.get("open") is not None
                            else 0.0
                        )
                        signal_base_data["ohlcv_fetched_successfully"] = (
                            True  # Observation data fetched AND validated (even if delayed)
                        )

                    except (
                        Exception
                    ) as e:  # Catch errors during observation candle timestamp parsing or initial check
                        error_msg = f"Error validating first observation candle timestamp: {e}. Cannot run backtest simulation."
                        if signal_base_data["error_message"] is None:
                            signal_base_data["error_message"] = error_msg
                        else:
                            signal_base_data["error_message"] += (
                                " | Simulation Error: " + error_msg
                            )
                        # This signal passed entry price determination, but simulation data is bad.
                        valid_observation_candles = (
                            []
                        )  # Explicitly set to empty to ensure 0 PnL for this signal for all strategies
                        signal_base_data["ohlcv_fetched_successfully"] = (
                            False  # Reflects validation failure
                        )
                        logging.warning(
                            f"Signal {processed_signals_count} backtest simulation skipped: {error_msg}"
                        )

                # --- Evaluate EACH strategy combination on THIS signal ---
                # Define iterators based on whether optimization is enabled for each TS type
                ts_up_act_iter = ts_up_act_levels if using_ts_up_optim else [None]
                ts_up_pct_iter = ts_up_pcts if using_ts_up_optim else [None]
                ts_down_act_iter = ts_down_act_levels if using_ts_down_optim else [None]
                # Corrected: Ensure we use ts_down_pcts if optimization is enabled
                ts_down_pct_iter = ts_down_pcts if using_ts_down_optim else [None]

                for tp_level in tp_levels:
                    for sl_level in sl_levels:
                        # --- Iterate through Trailing Stop params ONLY if optimization is enabled for that type ---
                        # TS Up Iteration
                        for ts_up_act in ts_up_act_iter:
                            for ts_up_pct in ts_up_pct_iter:

                                # TS Down Iteration
                                for ts_down_act in ts_down_act_iter:
                                    # Corrected: Iterate using ts_down_pct_iter
                                    for ts_down_pct in ts_down_pct_iter:

                                        strategy_key_parts = [tp_level, sl_level]
                                        strategy_name_parts = [
                                            f"TP{tp_level*100:.0f}",
                                            f"SL{sl_level*100:.0f}",
                                        ]

                                        # Conditionally add TS parameters to key and name if they are being optimized
                                        # Check if ts_up_act and ts_up_pct are not None (meaning we are in a TS Up optimization iteration)
                                        if (
                                            ts_up_act is not None
                                            and ts_up_pct is not None
                                        ):
                                            strategy_key_parts.extend(
                                                [ts_up_act, ts_up_pct]
                                            )
                                            strategy_name_parts.extend(
                                                [
                                                    f"TSUpAct{ts_up_act*100:.0f}",
                                                    f"TSUpPct{ts_up_pct*100:.0f}",
                                                ]
                                            )

                                        # Check if ts_down_act and ts_down_pct are not None (meaning we are in a TS Down optimization iteration)
                                        # Note: The structure allows combinations of TS Up and TS Down if both are enabled.
                                        if (
                                            ts_down_act is not None
                                            and ts_down_pct is not None
                                        ):
                                            strategy_key_parts.extend(
                                                [ts_down_act, ts_down_pct]
                                            )
                                            strategy_name_parts.extend(
                                                [
                                                    f"TSDwnAct{ts_down_act*100:.0f}",
                                                    f"TSDwnPct{ts_down_pct*100:.0f}",
                                                ]
                                            )

                                        strategy_key = tuple(strategy_key_parts)
                                        strategy_name = "_".join(strategy_name_parts)

                                        # Add a suffix if it's a purely basic strategy (no TS optimization params used in this specific combination)
                                        # This happens when using_ts_up_optim and using_ts_down_optim are both False, or when their loops yield None.
                                        is_basic_strategy = (
                                            ts_up_act is None and ts_up_pct is None
                                        ) and (
                                            ts_down_act is None and ts_down_pct is None
                                        )
                                        if is_basic_strategy:
                                            strategy_name += "_Basic"

                                        if (
                                            strategy_key
                                            not in optimization_results_current_channel
                                        ):
                                            optimization_results_current_channel[
                                                strategy_key
                                            ] = {
                                                "strategy_name": strategy_name,
                                                "tp": tp_level,  # Store params for easier access
                                                "sl": sl_level,
                                                "ts_up_act": ts_up_act,
                                                "ts_up_pct": ts_up_pct,
                                                "ts_down_act": ts_down_act,
                                                "ts_down_pct": ts_down_pct,
                                                "trade_details": [],  # List to store details for each signal under this strategy
                                                "wins": 0,
                                                "losses": 0,
                                                "other_exits": 0,
                                                "trades": 0,  # Counts trades where simulation ran successfully
                                                "consecutive_losses": 0,  # Current consecutive losses (reset on win or other exit)
                                                "max_consecutive_losses_ever": 0,  # Maximum consecutive losses ever hit
                                                "total_pnl_percent": 0.0,
                                                "avg_pnl_percent": 0.0,
                                                "win_rate_percent": 0.0,
                                                # Initial cumulative PnL list - will be populated later
                                                "cumulative_pnl_list": [],
                                            }

                                        # Pass actual parameter values, default to 0.0 or 1.0 for calculations if None
                                        # These defaults are only used *inside* the calculation functions if the strategy type isn't active for this combination
                                        current_ts_up_act_param = (
                                            ts_up_act if ts_up_act is not None else 0.0
                                        )
                                        current_ts_up_pct_param = (
                                            ts_up_pct if ts_up_pct is not None else 1.0
                                        )  # Trailing % is relative, 100% drop means price -> 0
                                        current_ts_down_act_param = (
                                            ts_down_act
                                            if ts_down_act is not None
                                            else 0.0
                                        )  # Activation % is relative loss
                                        current_ts_down_pct_param = (
                                            ts_down_pct
                                            if ts_down_pct is not None
                                            else 1.0
                                        )  # Recovery % is relative, 100% recovery means price -> lowest * 2

                                        # Check if backtest simulation can actually run for this signal (requires valid purchase price and observation data)
                                        # purchase_price is guaranteed > 0 if we reached here (due to continue statements above).
                                        if (
                                            signal_base_data.get(
                                                "ohlcv_fetched_successfully", False
                                            )
                                            and valid_observation_candles
                                            and purchase_price is not None
                                            and purchase_price > 0
                                        ):
                                            # Use the advanced calculator if EITHER TS Up or TS Down optimization is enabled OR if the current strategy combination includes TS params
                                            if (
                                                using_ts_up_optim
                                                or using_ts_down_optim
                                                or not is_basic_strategy
                                            ):
                                                pnl, res_type, trade_events = (
                                                    calculate_profits_advanced(
                                                        valid_observation_candles,  # <-- Pass the VALID OBSERVATION candles
                                                        purchase_price,  # <-- Use the determined purchase price
                                                        tp_level,
                                                        sl_level,
                                                        current_ts_up_act_param,  # Pass the iterated value or default
                                                        current_ts_up_pct_param,  # Pass the iterated value or default
                                                        current_ts_down_act_param,  # Pass the iterated value or default
                                                        current_ts_down_pct_param,  # Pass the iterated value or default
                                                    )
                                                )
                                            # Use the basic calculator ONLY if TS optimization is NOT enabled AND the current strategy combination is basic
                                            elif is_basic_strategy:
                                                pnl, res_type, trade_events = (
                                                    calculate_profits_basic(
                                                        valid_observation_candles,  # <-- Pass the VALID OBSERVATION candles
                                                        purchase_price,  # <-- Use the determined purchase price
                                                        tp_level,
                                                        sl_level,
                                                    )
                                                )
                                            else:
                                                # This case shouldn't be reachable with the current logic flow
                                                logging.error(
                                                    f"Internal Logic Error: Unhandled strategy parameter combination: {strategy_name}"
                                                )
                                                pnl = 0.0
                                                res_type = "Internal Logic Error"
                                                trade_events = [
                                                    "Internal logic error: unhandled strategy combination."
                                                ]

                                            # Log the outcome for this signal and strategy
                                            logging.debug(
                                                f"  Signal {processed_signals_count} ({token_ca}) | Strategy {strategy_name}: PnL {pnl:.2f}%, Result: {res_type}"
                                            )

                                        else:
                                            # If simulation couldn't run for this signal (no valid observation data, or invalid price), PnL is 0
                                            pnl = 0.0
                                            res_type = "Simulation Failed"
                                            trade_events = [
                                                signal_base_data.get(
                                                    "error_message",
                                                    "No observation data, invalid price, or simulation issue.",
                                                )
                                            ]  # Include error message if available
                                            # This signal does NOT count towards strategy's aggregate trade count, wins, losses, etc.
                                            logging.debug(
                                                f"  Signal {processed_signals_count} ({token_ca}) | Strategy {strategy_name}: Simulation skipped, PnL 0."
                                            )

                                        # Create detailed data for this specific trade (signal + strategy)
                                        trade_detail_for_this_signal_and_strategy = {
                                            "trade_signal_channel_name": current_channel_name,
                                            "trade_token_ca": token_ca,
                                            "trade_call_timestamp": call_timestamp.isoformat(),  # Store ISO string of signal time
                                            "trade_pair_address": pair_address,
                                            "trade_entry_price_source": signal_base_data.get(
                                                "entry_price_source", ""
                                            ),  # Source of the entry price for this trade
                                            "trade_entry_candle_timestamp": signal_base_data.get(
                                                "entry_candle_timestamp", ""
                                            ),  # Timestamp of the candle/point used for entry
                                            "trade_entry_candle_price_used": signal_base_data.get(
                                                "entry_candle_price_used"
                                            ),  # Price value actually used for calculations (can be None)
                                            "trade_purchase_price": purchase_price,  # This is the same as trade_entry_candle_price_used now, keep for clarity? Or maybe just use trade_entry_candle_price_used. Let's keep it for now. (Can be None)
                                            "trade_mc_at_call": approximated_mc_at_call,  # MC value derived at signal time (Can be None)
                                            "trade_pnl_percent": pnl,
                                            "trade_exit_reason": res_type,
                                            "trade_event_log": trade_events,
                                            # Include status flags from the signal base data for this trade
                                            "trade_obs_ohlcv_success": signal_base_data.get(
                                                "ohlcv_fetched_successfully", False
                                            ),  # Was observation data successfully fetched & validated for this signal?
                                            "trade_num_obs_candles": signal_base_data.get(
                                                "num_candles_fetched", 0
                                            ),  # How many obs candles were used/available
                                        }
                                        # Append this trade detail to the specific strategy's list
                                        optimization_results_current_channel[
                                            strategy_key
                                        ]["trade_details"].append(
                                            trade_detail_for_this_signal_and_strategy
                                        )

                                        # Update the 'strategy_outcomes' section for this signal in the ALL_SIGNALS_CSV data structure
                                        # This structure holds the outcome PER SIGNAL, regardless of strategy.
                                        # We need to ensure this is updated only once per signal with its core data,
                                        # and then outcomes for each strategy are added to its 'strategy_outcomes' sub-dict.

                                        # Find the existing signal entry in the all_signals_data_current_channel list
                                        # Use a unique identifier like token_ca + call_timestamp
                                        signal_identifier = (
                                            token_ca,
                                            call_timestamp.isoformat(),
                                        )
                                        signal_entry_for_all_csv = next(
                                            (
                                                item
                                                for item in all_signals_data_current_channel
                                                if (
                                                    item["token_ca"],
                                                    item["call_timestamp"],
                                                )
                                                == signal_identifier
                                            ),
                                            None,  # Should not be None as it was appended at the start of the signal loop
                                        )
                                        if signal_entry_for_all_csv:
                                            # Add the outcome for this specific strategy to the signal's outcomes dictionary
                                            signal_entry_for_all_csv[
                                                "strategy_outcomes"
                                            ][strategy_name] = {
                                                "pnl": pnl,
                                                "result": res_type,
                                                "trade_events": trade_events,  # Include trade events in ALL_SIGNALS CSV structure
                                            }
                                        else:
                                            # This indicates an issue if signal_base_data wasn't appended correctly before the inner loops
                                            logging.error(
                                                f"Assertion Failed: Could not find signal data for {token_ca} @ {call_timestamp.isoformat()} in all_signals_data_current_channel to add strategy outcome {strategy_name}. This should not happen."
                                            )
                                            # Recovery: Add a minimal entry, but this indicates a potential flow problem
                                            # This fallback creation might not fully match the original signal_base_data,
                                            # but prevents a crash and indicates the problem in the output.
                                            temp_signal_data = {
                                                "channel_name": current_channel_name,
                                                "token_ca": token_ca,
                                                "call_timestamp": call_timestamp.isoformat(),
                                                "error_message": "Partial Data Due to Internal Error (Signal entry not found)",
                                                "strategy_outcomes": {
                                                    strategy_name: {
                                                        "pnl": pnl,
                                                        "result": res_type,
                                                        "trade_events": trade_events,
                                                    }
                                                },
                                                # Populate other fields with None or default values indicating missing data
                                                "purchase_price": None,
                                                "approximated_mc_at_call": None,
                                                "pair_address": None,
                                                "ohlcv_fetched_successfully": False,
                                                "num_candles_fetched": 0,
                                                "first_obs_candle_timestamp": None,
                                                "first_obs_candle_open": None,
                                                "entry_candle_timestamp": None,
                                                "entry_candle_price_used": None,
                                                "mc_extracted_from_message": False,
                                                "raw_mc_text_in_message": None,
                                                "entry_price_source": "Internal Error",
                                                "first_candle_raw": None,
                                            }
                                            all_signals_data_current_channel.append(
                                                temp_signal_data
                                            )

            # --- After the loop finishes processing ALL signals for the channel ---
            logging.info(
                f"\n--- Finalizing strategy results for channel: {current_channel_name} ---"
            )
            # Iterate over a copy of the dict if you might delete items, otherwise iterate directly
            for strategy_key, results in list(
                optimization_results_current_channel.items()
            ):  # Use list() for safe iteration if removing items

                # --- Recalculate aggregated strategy stats based ONLY on trades with valid observation data ---
                # This ensures stats like Win Rate, Total PnL, etc., reflect only trades where a simulation actually happened.
                # Also handles the case where a strategy might have 0 trades with valid observation data.
                valid_trades_for_strategy = [
                    td
                    for td in results["trade_details"]
                    if td.get("trade_obs_ohlcv_success", False)
                ]

                results["wins"] = sum(
                    1
                    for td in valid_trades_for_strategy
                    if td["trade_pnl_percent"] > 1e-9
                )
                results["losses"] = sum(
                    1
                    for td in valid_trades_for_strategy
                    if td["trade_pnl_percent"] < -1e-9
                )
                results["other_exits"] = sum(
                    1
                    for td in valid_trades_for_strategy
                    if abs(td["trade_pnl_percent"]) <= 1e-9
                )  # Treat near-zero as other exit
                results["trades"] = len(
                    valid_trades_for_strategy
                )  # Correctly count only trades with valid data
                results["total_pnl_percent"] = sum(
                    td["trade_pnl_percent"] for td in valid_trades_for_strategy
                )

                # Recalculate max consecutive losses based *only* on trades with valid observation data
                current_consec_losses = 0
                max_consec_losses = 0
                for td in results[
                    "trade_details"
                ]:  # Iterate through all trades to find consecutive losses chronologically
                    if td.get(
                        "trade_obs_ohlcv_success", False
                    ):  # Only consider trades with valid observation data for sequence
                        if td["trade_pnl_percent"] < -1e-9:
                            current_consec_losses += 1
                        else:
                            current_consec_losses = 0
                        max_consec_losses = max(
                            max_consec_losses, current_consec_losses
                        )
                    # else: # If a trade had no valid observation data, does it break consecutive losses?
                    # The logic here assumes only trades with valid data matter for consecutive losses.
                    # A simulation failure isn't a "loss" from the strategy's perspective, just an unusable signal.
                    # So, we don't reset consecutive_losses here.
                results["max_consecutive_losses_ever"] = max_consec_losses

                # Calculate win rate and avg PnL using the updated 'trades' count
                results["win_rate_percent"] = (
                    (results["wins"] / results["trades"]) * 100
                    if results["trades"] > 0
                    else 0.0
                )
                results["avg_pnl_percent"] = (
                    (results["total_pnl_percent"] / results["trades"])
                    if results["trades"] > 0
                    else 0.0
                )

                # Sort trade_details by original signal timestamp for correct cumulative PnL calculation
                results["trade_details"].sort(
                    key=lambda x: datetime.datetime.fromisoformat(
                        x["trade_call_timestamp"]
                    ).replace(tzinfo=pytz.utc)
                )

                # Calculate cumulative PnL only for trades where simulation ran successfully
                cumulative_pnl_list = []
                current_cumulative_pnl = 0.0
                for td in results["trade_details"]:
                    if td.get(
                        "trade_obs_ohlcv_success", False
                    ):  # Only include trades with valid observation data
                        current_cumulative_pnl += td["trade_pnl_percent"]
                        cumulative_pnl_list.append(
                            current_cumulative_pnl
                        )  # Add the cumulative PnL *after* this trade
                    # Note: Trades where simulation failed contribute 0 to cumulative PnL and are effectively skipped in the plot
                results["cumulative_pnl_list"] = cumulative_pnl_list

                # If after recalculating, the strategy still doesn't meet the minimum trades filter, remove it from the dict
                # This ensures only strategies that actually qualify appear in subsequent filtering, JSON, and "Best Trades" CSV
                if results.get("trades", 0) < MIN_TRADES_FOR_FILTER:
                    logging.info(
                        f"Strategy {results.get('strategy_name', strategy_key)} for channel {current_channel_name} had only {results.get('trades', 0)} valid trades, less than required {MIN_TRADES_FOR_FILTER}. Removing from final consideration."
                    )
                    del optimization_results_current_channel[strategy_key]
                    continue  # Skip remaining processing for this strategy

                logging.info(
                    f"  Strategy {results.get('strategy_name', strategy_key)}: Trades={results['trades']}, TotalPnL={results['total_pnl_percent']:.2f}%, WinRate={results['win_rate_percent']:.1f}%, MaxCL={results['max_consecutive_losses_ever']}"
                )

            # Find the best strategy for the channel based on total PnL *that also meets filter criteria*
            best_strategy_for_channel_key = None
            best_results_for_channel = None

            # Score function that incorporates filters
            def filtered_channel_score(results_dict):
                if results_dict is None:
                    return -float("inf")
                # The optimization_results_current_channel now only contains strategies that passed MIN_TRADES_FOR_FILTER.
                # So, we only need to check the remaining filter criteria (WR, MaxCL) here.
                # But for safety and clarity, calling the full meets_filter_criteria is fine.
                if not meets_filter_criteria(
                    results_dict,
                    MIN_REQUIRED_WIN_RATE_PERCENT,
                    MAX_ALLOWED_CONSECUTIVE_LOSSES,
                    MIN_TRADES_FOR_FILTER,  # This check is somewhat redundant here due to prior filtering
                ):
                    return -float("inf")  # Give a very low score if filters not met

                # Score based on Total PnL for strategies that pass filters
                return results_dict.get("total_pnl_percent", -float("inf"))

            # Sort strategies based on the filtered score (using the potentially filtered optimization_results_current_channel)
            sorted_strategies_in_channel = sorted(
                optimization_results_current_channel.items(),
                key=lambda item: filtered_channel_score(item[1]),
                reverse=True,
            )

            # The top strategy after sorting by filtered_channel_score is the best that meets criteria
            if sorted_strategies_in_channel and filtered_channel_score(
                sorted_strategies_in_channel[0][1]
            ) > -float(
                "inf"
            ):  # Check if the top score is not the failure score
                best_strategy_for_channel_key, best_results_for_channel = (
                    sorted_strategies_in_channel[0]
                )
                logging.info(
                    f"Best strategy for channel {current_channel_name}: {best_results_for_channel.get('strategy_name', best_strategy_for_channel_key)} MEETS filtering criteria. Total PnL {best_results_for_channel['total_pnl_percent']:.2f}%"
                )
                best_strategies_per_channel[current_channel_name] = (
                    best_strategy_for_channel_key,
                    best_results_for_channel,
                )
            elif (
                optimization_results_current_channel
            ):  # Check if there were any strategies that passed MIN_TRADES but failed other filters
                # Log info about the top strategy *before* the final filtering (but after MIN_TRADES filtering)
                raw_best_strategy = max(
                    optimization_results_current_channel.values(),
                    key=lambda item: item.get("total_pnl_percent", -float("inf")),
                    default=None,  # Handle case where dict is empty (no strategies passed MIN_TRADES)
                )
                if raw_best_strategy:
                    logging.info(
                        f"Top strategy by raw PnL ({raw_best_strategy.get('strategy_name', 'Unknown')}) for channel {current_channel_name} did NOT MEET filtering criteria (after Min Trades filter). (TotPnL:{raw_best_strategy['total_pnl_percent']:.2f}%, WR:{raw_best_strategy['win_rate_percent']:.1f}%, MaxCL:{raw_best_strategy['max_consecutive_losses_ever']}, Trades:{raw_best_strategy['trades']}). Filter: WR>={MIN_REQUIRED_WIN_RATE_PERCENT}%, MaxCL<={MAX_ALLOWED_CONSECUTIVE_LOSSES}, Trades>={MIN_TRADES_FOR_FILTER}."
                    )
                else:
                    logging.info(
                        f"No strategies had any valid trades ({MIN_TRADES_FOR_FILTER} or more) to evaluate against filters in channel {current_channel_name}."
                    )
            else:
                logging.info(
                    f"No strategies had any valid trades ({MIN_TRADES_FOR_FILTER} or more) to evaluate against filters in channel {current_channel_name}."
                )

            # all_channels_signals_details structure is already built during the signal loop

        # --- After processing ALL channels ---
        logging.info(f"\n\n===== BACKTESTING COMPLETE =====")
        logging.info(f"\n===== RESULTS ANALYSIS =====")

        # --- Plotting Equity Curves ---
        logging.info(
            f"\n--- Plotting Best Strategy Equity Curves Per Channel (Meeting Filter Criteria) ---"
        )

        if not best_strategies_per_channel:
            logging.info(
                "No best strategies found for any channel that met the filter criteria. Skipping plotting."
            )
        else:
            fig, ax1 = plt.subplots(figsize=(16, 9))
            ax2 = None
            plot_successful_overall = False
            plot_colors = [
                "blue",
                "green",
                "red",
                "cyan",
                "magenta",
                "yellow",
                "black",
                "orange",
                "purple",
                "brown",
                "teal",
                "coral",
                "lime",
                "navy",
                "olive",
                "pink",
                "skyblue",
                "violet",
                "salmon",
                "gold",
            ]
            color_index = 0

            # Sort for plotting based on the filtered score
            sorted_best_strategies_for_plot = sorted(
                best_strategies_per_channel.items(),
                key=lambda item: filtered_channel_score(item[1][1]),
                reverse=True,
            )

            for channel_name, (
                strategy_key,
                results,
            ) in sorted_best_strategies_for_plot:

                label_params = results.get("strategy_name", str(strategy_key))

                # Use cumulative_pnl_list which is filtered for valid trades
                if not results.get("cumulative_pnl_list"):
                    logging.warning(
                        f"No cumulative PnL data for best strategy ({label_params}) in channel {channel_name} after filtering for valid trades. Skipping plot for this channel."
                    )
                    continue

                # Trades axis corresponds *only* to trades that had valid observation data and were included in cumulative PnL
                trades_axis = range(1, len(results["cumulative_pnl_list"]) + 1)
                curr_color = plot_colors[color_index % len(plot_colors)]
                label = f"{channel_name}: {label_params} (TotPnL {results['total_pnl_percent']:.1f}%)"
                ax1.plot(
                    trades_axis,
                    results["cumulative_pnl_list"],
                    marker=".",
                    linestyle="-",
                    label=label,
                    color=curr_color,
                    zorder=3,
                )
                plot_successful_overall = True

                # Individual PnL bars should also correspond *only* to trades with valid observation data
                y_bars = [
                    td["trade_pnl_percent"]
                    for td in results["trade_details"]
                    if td.get("trade_obs_ohlcv_success", False)
                ]

                if y_bars:
                    if ax2 is None:
                        ax2 = ax1.twinx()
                        ax2.set_ylabel("Individual Trade P&L (%)", color="dimgray")
                        ax2.tick_params(axis="y", labelcolor="dimgray")
                        ax2.grid(False)

                    # Need to ensure the bars align with the plotted points on the x-axis
                    # Use the same trades_axis for the bars
                    ax2.bar(
                        trades_axis,
                        y_bars,
                        width=0.6,
                        alpha=0.25,
                        color=curr_color,
                        zorder=0,
                    )
                color_index += 1

            if plot_successful_overall:
                ax1.set_xlabel(
                    f"Number of Filtered Trades (Chronological per Channel, Min Trades >= {MIN_TRADES_FOR_FILTER})"
                )  # Clarify axis label
                ax1.set_ylabel("Cumulative P&L (%)")
                filter_params_str = f"Filter: WR >= {MIN_REQUIRED_WIN_RATE_PERCENT}%, Max CL <= {MAX_ALLOWED_CONSECUTIVE_LOSSES}, Trades >= {MIN_TRADES_FOR_FILTER}"
                # Add clarification about entry price sources and observation delay
                entry_price_source_note = "Entry Price: Prioritized Message MC (using Approx Total Supply), fallback to Historical Close"
                obs_warning_str = (
                    f"Observation data delay > {MAX_ALLOWED_OBSERVATION_DELAY_SECONDS}s might affect results."
                    if MAX_ALLOWED_OBSERVATION_DELAY_SECONDS
                    < (OBSERVATION_WINDOW_MINUTES * 60)
                    else ""
                )

                ax1.set_title(
                    f"Best Strategy Equity Curves Per Channel ({OHLCV_TIMEFRAME}, {OBSERVATION_WINDOW_MINUTES}min window)\n"
                    f"{entry_price_source_note}. {filter_params_str}\n"
                    f"{obs_warning_str}"
                )
                ax1.grid(True, linestyle="--", zorder=1)
                ax1.axhline(0, color="black", linewidth=0.8, zorder=2)

                handles1, labels1 = ax1.get_legend_handles_labels()
                handles2, labels2 = [], []
                if ax2 is not None:
                    # Create a dummy handle for the bar legend
                    bar_patch = Patch(
                        facecolor="gray", alpha=0.3, label="Individual Trade P&L (bars)"
                    )
                    handles2, labels2 = [bar_patch], ["Individual Trade P&L (bars)"]

                # Combine and sort handles/labels for the legend
                combined_legend_items = sorted(
                    zip(handles1 + handles2, labels1 + labels2), key=lambda x: x[1]
                )
                if combined_legend_items:
                    handles, labels = zip(*combined_legend_items)
                else:
                    handles, labels = [], []

                ax1.legend(
                    handles,
                    labels,
                    loc="upper left",
                    bbox_to_anchor=(1.02, 1),
                    borderaxespad=0.0,
                    fontsize="small",
                )
                fig.tight_layout(
                    rect=[0, 0, 0.82, 1]
                )  # Adjust layout to make space for legend

                logging.info("Displaying plot...")
                plt.show()
                logging.info("Plotting complete.")
            else:
                logging.info("No data meeting filter criteria to plot.")

        # --- START: Export ALL Signals and ALL Strategy Outcomes to CSV ---
        logging.info("\n--- Exporting All Signals and All Strategy Outcomes to CSV ---")
        # Use the already populated all_channels_signals_details dictionary
        combined_signals_csv = [
            item
            for signals_list in all_channels_signals_details.values()
            for item in signals_list
        ]

        if combined_signals_csv:
            filename_csv = f"backtest_ALL_SIGNALS_ALL_STRATEGIES_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            fieldnames = set()
            if combined_signals_csv:
                for row in combined_signals_csv:
                    # Add base fields excluding strategy outcomes and raw candle data initially
                    fieldnames.update(
                        k
                        for k in row.keys()
                        if k not in ["strategy_outcomes", "first_candle_raw"]
                    )
                    # Add fields for each strategy outcome found across all signals
                    for strat_name in row.get("strategy_outcomes", {}):
                        fieldnames.add(f"{strat_name}_pnl")
                        fieldnames.add(f"{strat_name}_result")
                        fieldnames.add(
                            f"{strat_name}_trade_events"
                        )  # Include trade events in ALL CSV
                # Manually add first_candle_raw back as it's a specific case
                fieldnames.add("first_candle_raw")

            # Define a preferred order for the CSV columns
            preferred_fields_order = [
                "channel_name",
                "token_ca",
                "call_timestamp",
                "pair_address",
                "entry_price_source",  # Source of the entry price
                "mc_extracted_from_message",  # Did we extract MC from message?
                "raw_mc_text_in_message",  # Raw text of MC found in message
                "entry_candle_timestamp",  # Timestamp of candle used for entry price (if historical)
                "entry_candle_price_used",  # Price used for entry (close if historical, or calculated MC price)
                "purchase_price",  # This should now ideally be the same as entry_candle_price_used
                "approximated_mc_at_call",  # MC value derived at signal time
                "error_message",
                "ohlcv_fetched_successfully",  # Refers to observation window fetch and validation
                "num_candles_fetched",  # Refers to number of candles in observation window
                "first_obs_candle_timestamp",
                "first_obs_candle_open",
                "first_candle_raw",  # Raw data of the first observation candle
            ]
            # Ensure all identified fields are in the final list, prioritizing the preferred order
            ordered_fields = [f for f in preferred_fields_order if f in fieldnames]
            ordered_fields.extend(
                sorted([f for f in fieldnames if f not in ordered_fields])
            )

            try:
                with open(filename_csv, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(
                        f, fieldnames=ordered_fields, extrasaction="ignore"
                    )
                    writer.writeheader()
                    for row_data in combined_signals_csv:
                        # Create a flat dictionary for the current row
                        flat_row = {}

                        # Add base fields, handling specific formatting for numbers and JSON fields
                        for field in ordered_fields:
                            if (
                                field == "strategy_outcomes"
                            ):  # Skip the nested dict here
                                continue
                            elif field in [
                                "purchase_price",
                                "entry_candle_price_used",
                                "approximated_mc_at_call",
                                "first_obs_candle_open",
                            ]:
                                value = row_data.get(field)
                                if value is not None:
                                    # Use appropriate formatting for numerical values
                                    flat_row[field] = (
                                        f"{value:.10f}"
                                        if field
                                        in [
                                            "purchase_price",
                                            "entry_candle_price_used",
                                            "first_obs_candle_open",
                                        ]
                                        else f"{value:.2f}"
                                    )  # .10f for price, .2f for MC
                                else:
                                    flat_row[field] = ""
                            elif field == "first_candle_raw":
                                raw_candle_data = row_data.get(field)
                                if raw_candle_data is not None:
                                    try:
                                        flat_row[field] = json.dumps(raw_candle_data)
                                    except Exception as e:
                                        logging.warning(
                                            f"CSV Export Error: Could not serialize {field} for signal {row_data.get('token_ca')}: {e}"
                                        )
                                        flat_row[field] = "Serialization Error"
                                else:
                                    flat_row[field] = ""
                            elif (
                                field == "trade_event_log"
                            ):  # This field is now handled *inside* strategy_outcomes
                                continue
                            elif field.endswith(("_pnl", "_result", "_trade_events")):
                                # Strategy outcome fields will be handled in the next loop
                                continue
                            else:
                                # Default handling for other fields
                                value = row_data.get(field)
                                flat_row[field] = value if value is not None else ""

                        # Add strategy outcome fields
                        for strat_name, strat_val in row_data.get(
                            "strategy_outcomes", {}
                        ).items():
                            pnl_value = strat_val.get("pnl")
                            if pnl_value is not None:
                                flat_row[f"{strat_name}_pnl"] = (
                                    f"{pnl_value:.4f}"  # Format PnL as percentage
                                )
                            else:
                                flat_row[f"{strat_name}_pnl"] = ""

                            flat_row[f"{strat_name}_result"] = strat_val.get(
                                "result", ""
                            )

                            # Serialize trade events
                            try:
                                events_list = strat_val.get(
                                    "trade_events", []
                                )  # Use 'trade_events' key here
                                if events_list is not None:
                                    flat_row[f"{strat_name}_trade_events"] = json.dumps(
                                        events_list
                                    )
                                else:
                                    flat_row[f"{strat_name}_trade_events"] = (
                                        "[]"  # Ensure empty list is exported as "[]"
                                    )
                            except Exception as e:
                                logging.warning(
                                    f"CSV Export Error: Unexpected error serializing trade_events for signal {row_data.get('token_ca')}, strategy {strat_name}: {e}"
                                )
                                flat_row[f"{strat_name}_trade_events"] = (
                                    f"Unexpected Error: {str(e)}"
                                )

                        writer.writerow(flat_row)
                logging.info(
                    f"Detailed signal data (all strategies) exported to {filename_csv}"
                )
            except IOError as e:
                logging.error(f"CSV export error for {filename_csv}: {e}")

        # --- END: Export ALL Signals and ALL Strategy Outcomes to CSV ---

        # --- START: Sniper Bot Config JSON Export ---
        logging.info(
            "\n--- Generating Sniper Bot Configurations (Meeting Filter Criteria) ---"
        )
        sniper_bot_configs = []
        if best_strategies_per_channel:
            # Sort for JSON export based on the filtered score
            sorted_best_strategies_for_json = sorted(
                best_strategies_per_channel.items(),
                key=lambda item: filtered_channel_score(item[1][1]),
                reverse=True,
            )

            for channel_name, (
                best_strategy_key,
                best_results,
            ) in sorted_best_strategies_for_json:
                # Re-check filter criteria defensively
                if not meets_filter_criteria(
                    best_results,
                    MIN_REQUIRED_WIN_RATE_PERCENT,
                    MAX_ALLOWED_CONSECUTIVE_LOSSES,
                    MIN_TRADES_FOR_FILTER,
                ):
                    logging.warning(
                        f"Strategy {best_results.get('strategy_name', best_strategy_key)} for channel {channel_name} unexpectedly failed filter criteria upon final check for JSON export. Skipping JSON export for this channel."
                    )
                    continue

                # Extract strategy parameters from the results dict (which stored them)
                tp = best_results.get("tp")  # Get directly from results dict
                sl = best_results.get("sl")  # Get directly from results dict
                ts_up_act = best_results.get("ts_up_act")
                ts_up_pct = best_results.get("ts_up_pct")
                ts_down_act = best_results.get("ts_down_act")
                ts_down_pct = best_results.get("ts_down_pct")

                # Ensure parameters are included based on whether TS optimization was enabled AND they are not None for this specific strategy
                parameters = {
                    "take_profit_percent": (
                        round(tp * 100, 2) if tp is not None else None
                    ),
                    "stop_loss_percent": round(sl * 100, 2) if sl is not None else None,
                }
                if (
                    using_ts_up_optim
                    and ts_up_act is not None
                    and ts_up_pct is not None
                ):
                    parameters["ts_up_activation_percent"] = round(ts_up_act * 100, 2)
                    parameters["ts_up_percentage"] = round(ts_up_pct * 100, 2)
                if (
                    using_ts_down_optim
                    and ts_down_act is not None
                    and ts_down_pct is not None
                ):
                    parameters["ts_down_activation_percent"] = round(
                        ts_down_act * 100, 2
                    )
                    parameters["ts_down_percentage"] = round(ts_down_pct * 100, 2)

                # Calculate average entry market cap from the trade details
                mc_values = [
                    td.get(
                        "trade_mc_at_call", 0
                    )  # Use the stored trade_mc_at_call value
                    for td in best_results.get("trade_details", [])
                    # Only average MC for trades that had valid observation data (were included in results)
                    if td.get("trade_obs_ohlcv_success", False)
                    and td.get("trade_mc_at_call") is not None
                    and td.get("trade_mc_at_call", 0) > 0
                ]
                avg_mc = sum(mc_values) / len(mc_values) if mc_values else None

                strategy_identifier = best_results.get(
                    "strategy_name", "UnnamedFilteredStrategy"
                )
                notes = f"Configuration for the best strategy in channel '{channel_name}' meeting criteria. Filter: WR >= {MIN_REQUIRED_WIN_RATE_PERCENT}%, Max CL <= {MAX_ALLOWED_CONSECUTIVE_LOSSES}, Trades >= {MIN_TRADES_FOR_FILTER}. Strategy: {strategy_identifier}"

                config_entry = {
                    "channel_name": channel_name,
                    "strategy_identifier": strategy_identifier,
                    "parameters": parameters,
                    "performance_summary_in_channel": {
                        "win_rate_percent": round(
                            best_results.get("win_rate_percent", 0), 2
                        ),
                        "number_of_trades": best_results[
                            "trades"
                        ],  # This is the count of trades with valid obs data
                        "total_pnl_percent": round(
                            best_results.get("total_pnl_percent", 0), 2
                        ),
                        "average_pnl_percent": round(
                            best_results.get("avg_pnl_percent", 0), 2
                        ),
                        "average_entry_market_cap": (
                            round(avg_mc) if avg_mc is not None else None
                        ),
                        "max_consecutive_losses": best_results.get(
                            "max_consecutive_losses_ever", 0
                        ),
                        "score": round(
                            filtered_channel_score(best_results), 2
                        ),  # Use the filtered score
                        "entry_price_determination_note": "Entry price for backtesting was either extracted from message MC using Approx Total Supply, or was the Close price of the latest historical candle <= signal time (fallback). Average MC is based on the value derived for each trade.",
                        "approx_total_supply_used": APPROX_TOTAL_SUPPLY,  # Add supply used for context
                    },
                    "notes_for_sniper_bot": notes,  # This note can be customized for the actual bot
                    "sniper_bot_implementation_note": "Adapt these parameters to your sniper bot's configuration format. Ensure your bot's entry logic (e.g., using message MC, pre-signal price) aligns with how these parameters were backtested.",
                }
                sniper_bot_configs.append(config_entry)

            if sniper_bot_configs:
                logging.info(
                    "Generated Sniper Bot Configurations (Meeting Filter Criteria):"
                )
                for idx, conf in enumerate(sniper_bot_configs):
                    logging.info(
                        f"  {idx+1}. Channel: {conf['channel_name']}, Strategy: {conf['strategy_identifier']}, Score: {conf['performance_summary_in_channel']['score']:.2f}, WinRate: {conf['performance_summary_in_channel']['win_rate_percent']:.1f}%, Trades: {conf['performance_summary_in_channel']['number_of_trades']}, MaxCL: {conf['performance_summary_in_channel']['max_consecutive_losses']}"
                    )
                save_json_choice = (
                    input(
                        "\nSave these best filtered strategies (per channel) as JSON for sniper bot? (yes/no): "
                    )
                    .strip()
                    .lower()
                )
                if save_json_choice == "yes":
                    json_filename = f"sniper_bot_configs_per_channel_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                    try:
                        with open(json_filename, "w", encoding="utf-8") as f:
                            json.dump(sniper_bot_configs, f, indent=4)
                        logging.info(
                            f"Sniper bot configurations saved to {json_filename}"
                        )
                    except IOError as e:
                        logging.error(
                            f"Could not save JSON configuration {json_filename}: {e}"
                        )
                else:
                    logging.info("Sniper bot configurations not saved.")
            else:
                logging.info(
                    "No filtered strategies found for any channel to save JSON configuration."
                )
        # --- END: Sniper Bot Config JSON Export ---

        # --- START: Export Trades of Best Performing Strategies to CSV ---
        logging.info("\n--- Exporting Trades of Best Performing Strategies to CSV ---")
        if best_strategies_per_channel:
            export_best_trades_choice = (
                input(
                    "\nExport trades of these best performing strategies (per channel) to CSV? (yes/no): "
                )
                .strip()
                .lower()
            )
            if export_best_trades_choice == "yes":
                all_best_strategy_trades_for_csv = []
                # Sort for CSV export based on the filtered score
                sorted_best_strategies_for_csv = sorted(
                    best_strategies_per_channel.items(),
                    key=lambda item: filtered_channel_score(item[1][1]),
                    reverse=True,
                )

                for strategy_origin_channel, (
                    strategy_key,
                    strategy_results,
                ) in sorted_best_strategies_for_csv:
                    # Extract strategy parameters from the results dict (which stored them)
                    strat_params_dict = {
                        "strategy_origin_channel": strategy_origin_channel,
                        "strategy_name": strategy_results.get(
                            "strategy_name", str(strategy_key)
                        ),
                        "strategy_tp_percent": f"{strategy_results.get('tp', 0) * 100:.2f}",
                        "strategy_sl_percent": f"{strategy_results.get('sl', 0) * 100:.2f}",
                        # Only include TS params if they were part of this strategy combination and are not None
                        "strategy_ts_up_activation_percent": (
                            f"{strategy_results.get('ts_up_act') * 100:.2f}"
                            if strategy_results.get("ts_up_act") is not None
                            else ""
                        ),
                        "strategy_ts_up_percentage": (
                            f"{strategy_results.get('ts_up_pct') * 100:.2f}"
                            if strategy_results.get("ts_up_pct") is not None
                            else ""
                        ),
                        "strategy_ts_down_activation_percent": (
                            f"{strategy_results.get('ts_down_act') * 100:.2f}"
                            if strategy_results.get("ts_down_act") is not None
                            else ""
                        ),
                        "strategy_ts_down_percentage": (
                            f"{strategy_results.get('ts_down_pct') * 100:.2f}"
                            if strategy_results.get("ts_down_pct") is not None
                            else ""
                        ),
                    }

                    for trade_data in strategy_results.get("trade_details", []):
                        # Only export trades that were included in the results aggregation (had valid observation data)
                        if not trade_data.get("trade_obs_ohlcv_success", False):
                            continue

                        csv_row = strat_params_dict.copy()
                        # Add trade-specific details
                        csv_row.update(
                            {
                                "trade_signal_channel_name": trade_data.get(
                                    "trade_signal_channel_name", ""
                                ),
                                "trade_token_ca": trade_data.get("trade_token_ca", ""),
                                # trade_call_timestamp is already an ISO string
                                "trade_call_timestamp": trade_data.get(
                                    "trade_call_timestamp", ""
                                ),
                                "trade_pair_address": trade_data.get(
                                    "trade_pair_address", ""
                                ),
                                # --- APPLY FORMATTING FOR BEST TRADES CSV - Trade Data ---
                                "trade_entry_price_source": trade_data.get(
                                    "trade_entry_price_source", ""
                                ),
                                "trade_entry_candle_timestamp": trade_data.get(
                                    "trade_entry_candle_timestamp", ""
                                ),
                                "trade_entry_candle_price_used": (
                                    f"{trade_data.get('trade_entry_candle_price_used', 0.0):.10f}"
                                    if trade_data.get("trade_entry_candle_price_used")
                                    is not None
                                    else ""
                                ),
                                "trade_purchase_price": (  # This should be the same as trade_entry_candle_price_used
                                    f"{trade_data.get('trade_purchase_price', 0.0):.10f}"
                                    if trade_data.get("trade_purchase_price")
                                    is not None
                                    else ""
                                ),
                                "trade_mc_at_call": (
                                    f"{trade_data.get('trade_mc_at_call', 0.0):.10f}"
                                    if trade_data.get("trade_mc_at_call") is not None
                                    else ""
                                ),
                                "trade_pnl_percent": f"{trade_data.get('trade_pnl_percent', 0.0):.4f}",
                                "trade_exit_reason": trade_data.get(
                                    "trade_exit_reason", ""
                                ),
                                # Include trade events in the best trades CSV
                                "trade_event_log": (
                                    json.dumps(trade_data.get("trade_event_log", []))
                                    if trade_data.get("trade_event_log") is not None
                                    else "[]"
                                ),
                                "trade_obs_ohlcv_success": trade_data.get(
                                    "trade_obs_ohlcv_success", False
                                ),
                                "trade_num_obs_candles": trade_data.get(
                                    "trade_num_obs_candles", 0
                                ),
                            }
                        )
                        all_best_strategy_trades_for_csv.append(csv_row)

                if all_best_strategy_trades_for_csv:
                    all_keys = set()
                    for row in all_best_strategy_trades_for_csv:
                        all_keys.update(row.keys())
                    # Define preferred order for best trades CSV
                    preferred_order_list = [
                        "strategy_origin_channel",
                        "strategy_name",
                        "strategy_tp_percent",
                        "strategy_sl_percent",
                        "strategy_ts_up_activation_percent",
                        "strategy_ts_up_percentage",
                        "strategy_ts_down_activation_percent",
                        "strategy_ts_down_percentage",
                        "trade_signal_channel_name",
                        "trade_token_ca",
                        "trade_call_timestamp",
                        "trade_pair_address",
                        "trade_entry_price_source",
                        "trade_entry_candle_timestamp",
                        "trade_entry_candle_price_used",
                        "trade_purchase_price",
                        "trade_mc_at_call",
                        "trade_pnl_percent",
                        "trade_exit_reason",
                        "trade_obs_ohlcv_success",
                        "trade_num_obs_candles",
                        "trade_event_log",
                    ]
                    final_fieldnames = [
                        f for f in preferred_order_list if f in all_keys
                    ]
                    final_fieldnames.extend(
                        sorted([f for f in all_keys if f not in final_fieldnames])
                    )

                    csv_filename = f"best_strategies_trades_per_channel_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                    try:
                        with open(csv_filename, "w", newline="", encoding="utf-8") as f:
                            writer = csv.DictWriter(
                                f, fieldnames=final_fieldnames, extrasaction="ignore"
                            )
                            writer.writeheader()
                            writer.writerows(all_best_strategy_trades_for_csv)
                        logging.info(
                            f"Trades of best performing strategies (per channel) exported to {csv_filename}"
                        )
                    except IOError as e:
                        logging.error(
                            f"Error exporting best strategies trades to CSV {csv_filename}: {e}"
                        )
                else:
                    logging.info(
                        "No trades from best performing strategies (per channel) meeting observation data criteria to export."
                    )
            else:
                logging.info(
                    "Export of best strategies' trades to CSV skipped by user."
                )
        else:
            logging.info("No best strategies per channel found to export trades from.")
        # --- END: Export Trades of Best Performing Strategies to CSV ---

    # --- Exception and Finally blocks ---
    except telethon.errors.PhoneNumberInvalidError:
        logging.critical("Invalid phone number.")
    except telethon.errors.PhoneCodeInvalidError:
        logging.critical("Invalid Telegram code.")
    except telethon.errors.SessionPasswordNeededError:
        logging.critical("2FA password needed.")
    except SystemExit:
        print("Script exiting gracefully due to SystemExit.")
        logging.info("Script exiting via SystemExit.")
    except KeyboardInterrupt:
        print("\nScript interrupted by user.")
        logging.info("Script interrupted by user.")
    except Exception as e:
        print("\nCRITICAL ERROR:")
        import traceback

        traceback.print_exc()
        logging.critical(f"Critical error during main execution: {e}", exc_info=True)
    finally:
        if client and client.is_connected():
            try:
                await client.disconnect()
                logging.info("Disconnected from Telegram.")
            except Exception as e:
                logging.error(f"Error during client disconnection: {e}", exc_info=True)
        logging.info("Script finished.")


# Make sure the OHLCV_TIMEFRAME_TO_SECONDS dictionary is defined globally below the function if not already defined.
# It was included in the previous response, but double check it's present in your full script.
# Example definition if needed:
# OHLCV_TIMEFRAME_TO_SECONDS = {
#     "10s": 10,
#     "30s": 30,
#     "1min": 60,
#     # ... other timeframes
# }


# --- __main__ block ---
# This block runs when the script is executed directly
if __name__ == "__main__":
    # Initial API key loading and basic validation (handled globally above where variables are defined)
    # If the script stopped *before* the "Loaded API keys" message, the issue is *before* this block,
    # likely in the global import or dotenv loading.
    # If it stops *immediately after* "Loaded API keys", the issue is *within* this block.

    # Check 1: All required API keys/Hashes are loaded and not empty.
    # This check is often redundant if settings.py/dotenv succeeded but good for safety.
    print("--- Check 1: Verifying API keys are loaded and not empty...")
    # Use the global variables loaded earlier.
    # Note: These variables should already be populated from dotenv/settings before this block runs.
    # The check below is defensive if the global loading somehow failed silently earlier.
    if not all([TELEGRAM_API_ID, TELEGRAM_API_HASH, MORALIS_API_KEY]):
        print(
            "CRITICAL: Required API keys/hashes are missing or empty. Please check your settings.py or .env file."
        )
        # Printing values with quotes helps see if they are empty strings
        print(f"TELEGRAM_API_ID: '{TELEGRAM_API_ID}'")
        print(f"TELEGRAM_API_HASH: '{TELEGRAM_API_HASH}'")
        print(f"MORALIS_API_KEY: '{MORALIS_API_KEY}'")
        # Use logging.critical here as well for consistency if LOG_LEVEL is high
        logging.critical("CRITICAL: Required API keys/hashes are missing or empty.")
        exit(1)  # Exit the script immediately
    print("--- Check 1 Passed.")

    # Check 2: Ensure TELEGRAM_API_ID is a valid integer.
    print("--- Check 2: Verifying Telegram API ID is a valid integer...")
    try:
        # This conversion already happened globally after dotenv/settings load.
        # We re-check the type here defensively, though the global try-except is the primary handler.
        if not isinstance(TELEGRAM_API_ID, int):
            # This case should only happen if the global try-except was removed or modified
            logging.critical(
                f"CRITICAL: TELEGRAM_API_ID '{TELEGRAM_API_ID}' is not an integer."
            )
            exit(1)
        print(f"--- Check 2 Passed. TELEGRAM_API_ID is {TELEGRAM_API_ID}")
    except Exception as e:
        # This catch is unlikely if the global conversion worked, but safe
        logging.critical(
            f"CRITICAL: Unexpected error during TELEGRAM_API_ID validation: {e}"
        )
        exit(1)

    # Determine which TS types are available for optimization based on OPTIMIZATION_PARAMS
    ts_up_act_levels = OPTIMIZATION_PARAMS.get("ts_up_activation_levels")
    ts_up_pcts = OPTIMIZATION_PARAMS.get("ts_up_percentages")
    ts_down_act_levels = OPTIMIZATION_PARAMS.get("ts_down_activation_levels")
    ts_down_pcts = OPTIMIZATION_PARAMS.get("ts_down_percentages")

    # Define flags for which TS types are included in the optimization space
    using_ts_up_optim = (
        ts_up_act_levels is not None
        and isinstance(ts_up_act_levels, list)
        and len(ts_up_act_levels) > 0
        and ts_up_pcts is not None
        and isinstance(ts_up_pcts, list)
        and len(ts_up_pcts) > 0
    )
    using_ts_down_optim = (
        ts_down_act_levels is not None
        and isinstance(ts_down_act_levels, list)
        and len(ts_down_act_levels) > 0
        and ts_down_pcts is not None
        and isinstance(ts_down_pcts, list)
        and len(ts_down_pcts) > 0
    )

    # Log which types of strategies will be considered for optimization
    if using_ts_up_optim and using_ts_down_optim:
        logging.info(
            "Optimization includes Fixed TP/SL, TS Up, AND TS Down variations."
        )
    elif using_ts_up_optim:
        logging.info("Optimization includes Fixed TP/SL AND TS Up variations.")
    elif using_ts_down_optim:
        logging.info("Optimization includes Fixed TP/SL AND TS Down variations.")
    else:
        logging.info("Optimization is limited to Fixed TP/SL variations only.")

    # Check 3: TP and SL levels lists are defined and not empty in OPTIMIZATION_PARAMS.
    print("--- Check 3: Verifying TP/SL levels are defined and not empty...")
    tp_levels = OPTIMIZATION_PARAMS.get(
        "tp_levels"
    )  # Get without default for this check
    sl_levels = OPTIMIZATION_PARAMS.get(
        "sl_levels"
    )  # Get without default for this check

    if not isinstance(tp_levels, list) or len(tp_levels) == 0:
        logging.critical(
            "CRITICAL: 'tp_levels' must be defined as a non-empty list in OPTIMIZATION_PARAMS. Exiting."
        )
        exit(1)
    if not isinstance(sl_levels, list) or len(sl_levels) == 0:
        logging.critical(
            "CRITICAL: 'sl_levels' must be defined as a non-empty list in OPTIMIZATION_PARAMS. Exiting."
        )
        exit(1)
    print("--- Check 3 Passed.")

    # Check 4: Validate TS Up parameters (if used for optimization)
    if using_ts_up_optim:
        print("--- Check 4: Validating TS Up parameters...")
        logging.info(
            f"TS Up Optimization Ranges: Activation Levels: {[lvl*100 for lvl in ts_up_act_levels]}%, Percentages: {[pct*100 for pct in ts_up_pcts]}%"
        )
        for level in ts_up_act_levels:
            if not isinstance(level, (int, float)) or level < 0:
                logging.critical(
                    f"CRITICAL: TS Up activation level '{level}' is invalid (must be a number >= 0). Exiting."
                )
                exit(1)
        for pct in ts_up_pcts:
            if not isinstance(pct, (int, float)) or pct <= 0 or pct >= 1:
                logging.critical(
                    f"CRITICAL: TS Up percentage '{pct}' is invalid (must be a number > 0 and < 1). Exiting."
                )
                exit(1)
        if isinstance(tp_levels, list) and tp_levels:
            max_ts_up_activation = max(ts_up_act_levels) if ts_up_act_levels else 0
            min_tp = min(tp_levels)
            if max_ts_up_activation > min_tp:
                logging.warning(
                    f"Maximum TS Up activation level ({max_ts_up_activation*100:.0f}%) is > minimum TP level ({min_tp*100:.0f}%). TS Up may not activate before TP is hit for some strategies where TP < TS_Up_Activation."
                )
        print("--- Check 4 Passed.")

    # Check 5: Validate TS Down parameters (if used for optimization)
    if using_ts_down_optim:
        print("--- Check 5: Validating TS Down parameters...")
        logging.info(
            f"TS Down Optimization: Activation Levels (Loss %): {[lvl*100 for lvl in ts_down_act_levels]}%, Percentages (Recovery %): {[pct*100 for pct in ts_down_pcts]}%"
        )
        for level in ts_down_act_levels:
            if not isinstance(level, (int, float)) or level < 0:
                logging.critical(
                    f"CRITICAL: TS Down activation level '{level}' is invalid (must be a number >= 0). Exiting."
                )
                exit(1)
        for pct in ts_down_pcts:
            if not isinstance(pct, (int, float)) or pct <= 0 or pct >= 1:
                logging.critical(
                    f"CRITICAL: TS Down percentage '{pct}' is invalid (must be a number > 0 and < 1). Exiting."
                )
                exit(1)
        if isinstance(sl_levels, list) and sl_levels:
            max_ts_down_activation = (
                max(ts_down_act_levels) if ts_down_act_levels else 0
            )
            max_sl = max(sl_levels)
            if max_ts_down_activation > max_sl:
                logging.warning(
                    f"Maximum TS Down activation level ({max_ts_down_activation*100:.0f}%) is > maximum SL level ({max_sl*100:.0f}%). TS Down might not activate before initial SL is hit for strategies with deeper SLs."
                )
        print("--- Check 5 Passed.")

    print(
        "--- All initial configuration checks passed. Starting asyncio event loop for main execution..."
    )
    try:
        # Run the main asynchronous function
        # This line calls the async main function and starts the event loop.
        # !! DO NOT put 'await' before asyncio.run() !!
        asyncio.run(main())  # <-- CORRECT CALL

    except SystemExit:
        # Catch intentional exits (like from exit(1)) to prevent a full traceback
        print("Script exiting gracefully due to SystemExit.")
        logging.info("Script exiting via SystemExit.")
    except KeyboardInterrupt:
        # Catch Ctrl+C (user interruption)
        print("\nScript interrupted by user.")
        logging.info("Script interrupted by user.")
    except Exception as e:
        # Catch any other unexpected exceptions during async execution
        print("\nCRITICAL ERROR:")
        import traceback

        traceback.print_exc()  # Print traceback to console
        logging.critical(
            f"Unhandled exception during asyncio run: {e}", exc_info=True
        )  # Log with traceback

    print("Asyncio event loop finished.")
    logging.info("Script execution completed.")
