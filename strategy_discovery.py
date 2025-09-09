# ---- strategy_discovery.py ----
import json
import multiprocessing  # Added for parallel processing
import os
import random
import sys
import time  # Used for sleep during reruns
import traceback
from datetime import datetime, timedelta, timezone

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# --- Streamlit Page Configuration ---
st.set_page_config(layout="wide", page_title="Strategy Discovery Engine (Backtesting)")
# --- Configuration ---
DEBUG_MODE = False
RECENT_TOKENS_TO_BACKTEST_COUNT = (
    1000  # Number of most recent tokens to consider for backtesting
)

# Determine number of worker processes
try:
    # Use n-1 cores, or at least 1 if only 1 core available
    WORKER_PROCESSES = 8
except NotImplementedError:
    WORKER_PROCESSES = 2  # Default if cpu_count fails
st.sidebar.caption(f"Using {WORKER_PROCESSES} parallel workers.")


# --- Global Default Configurations for Sidebar ---
_DEFAULT_NUMBER_OF_STRATEGIES_TO_DISCOVER = 5
_DEFAULT_MAX_DISCOVERY_ITERATIONS = 200  # This will now be "batches" of iterations
_DEFAULT_MIN_TRADES_FOR_CONSIDERATION = 5
_DEFAULT_MIN_PNL_FOR_CONSIDERATION = 10
_DEFAULT_TARGET_STRATEGY_PNL = 1000
_DEFAULT_MAX_CONSECUTIVE_LOSSES_ALLOWED = 10
_DEFAULT_LOCAL_DATA_PATH = (
    "/Users/tryt0n/Documents/ML-bot/logdata13maynew.csv"  # Replace with your path
)
_DEFAULT_LOCAL_DATA_WINDOW_MINUTES = 60

# --- Parameter Spaces ---
FIXED_BASE_PARAMS = {
    "MIN_MCAP_USD_AT_GRADUATION_ESTIMATED": 1000,
    "MAX_MCAP_USD_AT_GRADUATION_ESTIMATED": 2000000,
    "REBALANCE_START_BUY_USD": 50.0,
    "REBALANCE_CAP_BUY_USD": 100.0,
    "REBALANCE_WIN_INCREASE_PCT": 0.40,
    "REBALANCE_LOSS_DECREASE_PCT": 0.20,
}
BASE_PARAMS_TEMPLATE_RANGES = {
    "SECONDS_TO_HOLD_BEFORE_SELL": {"type": "int", "min": 60, "max": 1800, "step": 60},
    "TAKE_PROFIT_PERCENTAGE": {"type": "float", "min": 0.10, "max": 2.50, "step": 0.05},
    "STOP_LOSS_PERCENTAGE": {"type": "float", "min": 0.05, "max": 0.50, "step": 0.02},
    "TRAILING_STOP_LOSS_PCT": {
        "type": "float_choice",
        "options": [None, 0.05, 0.10, 0.15, 0.20],
    },
    "REBALANCE_ENABLED": {
        "type": "bool_choice",
        "options": [True],
    },  # Forcing rebalance for now as it's more complex
    "SIMULATED_INVESTMENT_PER_TRADE_USD": {  # Used if REBALANCE_ENABLED is False
        "type": "int_choice",
        "options": [50, 100, 250],
    },
    "min_calculated_mcap_ws": {
        "type": "int_choice",
        "options": [None, 1000, 5000, 10000, 20000, 50000],
    },
    "max_calculated_mcap_ws": {
        "type": "int_choice",
        "options": [None, 100000, 500000, 1000000, 2000000],
    },
    "min_dexs_volume_m5": {
        "type": "int_choice",
        "options": [None, 10000, 30000, 50000],
    },
    "min_ta_rsi_14_5m": {"type": "int_choice", "options": [None, 10, 20, 30]},
    "max_ta_rsi_14_5m": {"type": "int_choice", "options": [None, 70, 80, 90]},
    "min_percent_held_by_top_10_excl_lp": {
        "type": "float_choice",
        "options": [15.0],
    },
    "max_percent_held_by_top_10_excl_lp": {
        "type": "float_choice",
        "options": [40.0],
    },
    "min_Holder_1_Pct_Excl_LP": {
        "type": "float_choice",
        "options": [1.0],
    },
    "max_Holder_1_Pct_Excl_LP": {
        "type": "float_choice",
        "options": [6.0],
    },
}
STRATEGY_PARAMETER_SPACES = {
    "PF_DipBuy": {
        "SECONDS_TO_WAIT_BEFORE_BUY": {"type": "int", "min": 5, "max": 120, "step": 5},
        "DIP_PERCENTAGE_FROM_PEAK_TO_BUY": {
            "type": "float",
            "min": 0.15,
            "max": 0.50,
            "step": 0.05,
        },
        "MIN_RECOVERY_AFTER_DIP_PCT": {
            "type": "float",
            "min": 0.01,
            "max": 0.10,
            "step": 0.01,
        },
        "TAKE_PROFIT_PERCENTAGE": {  # Overrides base
            "type": "float",
            "min": 0.20,
            "max": 3.00,
            "step": 0.1,
        },
        "STOP_LOSS_PERCENTAGE": {  # Overrides base
            "type": "float",
            "min": 0.10,
            "max": 0.40,
            "step": 0.05,
        },
    },
    "PercentDownBuy": {
        "SECONDS_TO_WAIT_BEFORE_BUY": {"type": "int", "min": 5, "max": 60, "step": 5},
        "PERCENT_DOWN_TO_BUY_FROM_RECENT_HIGH": {
            "type": "float",
            "min": 0.10,
            "max": 0.50,
            "step": 0.05,
        },
        "LOOKBACK_FOR_RECENT_HIGH_SECONDS": {
            "type": "int",
            "min": 30,
            "max": 300,
            "step": 30,
        },
        "MIN_RECOVERY_AFTER_PERCENT_DOWN_PCT": {
            "type": "float",
            "min": 0.01,
            "max": 0.05,
            "step": 0.01,
        },
        "TAKE_PROFIT_PERCENTAGE": {  # Overrides base
            "type": "float",
            "min": 0.10,
            "max": 0.50,
            "step": 0.05,
        },
    },
    "Scalp": {
        "SECONDS_TO_WAIT_BEFORE_BUY": {"type": "int", "min": 1, "max": 30, "step": 2},
        "TAKE_PROFIT_PERCENTAGE": {  # Overrides base
            "type": "float",
            "min": 0.03,
            "max": 0.15,
            "step": 0.01,
        },
        "STOP_LOSS_PERCENTAGE": {  # Overrides base
            "type": "float",
            "min": 0.01,
            "max": 0.05,
            "step": 0.005,
        },
        "SECONDS_TO_HOLD_BEFORE_SELL": {  # Overrides base
            "type": "int",
            "min": 10,
            "max": 120,
            "step": 10,
        },
        "min_price_velocity_30s_pct": {
            "type": "float_choice",
            "options": [0.005, 0.01, 0.02],
        },
        "min_dexs_txns_m5_buys": {"type": "int_choice", "options": [5, 10, 15]},
        "TRAILING_STOP_LOSS_PCT": {  # Overrides base
            "type": "float_choice",
            "options": [None, 0.01, 0.02],
        },
    },
    "FibonacciProxy": {
        "SECONDS_TO_WAIT_BEFORE_BUY": {
            "type": "int",
            "min": 10,
            "max": 120,
            "step": 10,
        },
        "LOOKBACK_FOR_SWING_HIGH_LOW_SECONDS": {
            "type": "int",
            "min": 60,
            "max": 600,
            "step": 60,
        },
        "FIB_ENTRY_LEVEL_PCT_DOWN_FROM_HIGH": {
            "type": "float_choice",
            "options": [0.618, 0.382, 0.786, 0.9, 0.95],
        },
        "MIN_RECOVERY_AFTER_FIB_PCT": {
            "type": "float",
            "min": 0.01,
            "max": 0.03,
            "step": 0.005,
        },
        "TAKE_PROFIT_PERCENTAGE": {  # Overrides base
            "type": "float",
            "min": 0.20,
            "max": 1.0,
            "step": 0.05,
        },
        "min_ta_rsi_14_1m": {"type": "int_choice", "options": [None, 25, 30, 35]},
    },
}
ALL_STRATEGY_TYPES = list(STRATEGY_PARAMETER_SPACES.keys())

# --- SIDEBAR CONTROLS ---
# ... (Sidebar code remains the same) ...
st.sidebar.title("Discovery Controls")
st.sidebar.subheader("Strategy Types to Discover")
selected_strategy_types_config = []
for strat_type in ALL_STRATEGY_TYPES:
    is_selected = st.sidebar.checkbox(
        strat_type,
        value=True,
        key=f"select_strat_type_{strat_type}_v8_par",  # Changed key
    )
    if is_selected:
        selected_strategy_types_config.append(strat_type)
st.sidebar.markdown("---")
number_of_strategies_to_discover_config = st.sidebar.number_input(
    "Strategies to Discover",
    1,
    20,
    _DEFAULT_NUMBER_OF_STRATEGIES_TO_DISCOVER,
    1,
    key="dsc_num_strats_v8_par",
)
max_discovery_iterations_config = (
    st.sidebar.number_input(  # This is now "Number of Batches"
        "Max Batches of Iterations",
        10,
        10000,  # Increased max for batch processing
        (
            _DEFAULT_MAX_DISCOVERY_ITERATIONS // WORKER_PROCESSES
            if WORKER_PROCESSES > 0
            else _DEFAULT_MAX_DISCOVERY_ITERATIONS
        ),  # Adjust default
        1,
        key="dsc_max_iter_v8_par",
        help=f"Each batch processes {WORKER_PROCESSES} strategies in parallel.",
    )
)
min_trades_config = st.sidebar.number_input(
    "Min Trades/Strategy",
    1,
    100,
    _DEFAULT_MIN_TRADES_FOR_CONSIDERATION,
    1,
    key="dsc_min_trades_v8_par",
)
min_pnl_config = st.sidebar.number_input(
    "Min PNL/Strategy ($)",
    -500,
    10000,
    _DEFAULT_MIN_PNL_FOR_CONSIDERATION,
    1,
    key="dsc_min_pnl_v8_par",
)
target_pnl_config = st.sidebar.number_input(
    "Target PNL for Top Strategy ($)",
    0,
    20000,
    _DEFAULT_TARGET_STRATEGY_PNL,
    100,
    key="dsc_target_pnl_v8_par",
)
max_losses_config = st.sidebar.number_input(
    "Max Consecutive Losses",
    3,
    50,
    _DEFAULT_MAX_CONSECUTIVE_LOSSES_ALLOWED,
    1,
    key="dsc_max_losses_v8_par",
)
data_path_config = st.sidebar.text_input(
    "Historical Data CSV Path", _DEFAULT_LOCAL_DATA_PATH, key="dsc_data_path_v8_par"
)
data_window_min_config = st.sidebar.number_input(
    "Data Window/Token (min)",
    5,
    240,
    _DEFAULT_LOCAL_DATA_WINDOW_MINUTES,
    5,
    key="dsc_data_win_v8_par",
)


# --- Feature Names ---
# ... (ALL_FEATURE_NAMES remains the same) ...
ALL_FEATURE_NAMES = [
    "approx_time_to_graduate_seconds",
    "price_at_detection_usd",
    "pre_detection_ath_usd",
    "pre_detection_atl_usd",
    "pre_detection_volume_usd",
    "pre_detection_candles_count",
    "current_usd_price_dexscreener",
    "current_usd_price_moralis",
    "ath_usd_price_ws",
    "atl_usd_price_ws",
    "price_velocity_30s_pct",
    "time_to_100k_mcap_seconds",
    "time_to_1m_mcap_seconds",
    "price_delta_1m_ws",
    "price_delta_5m_ws",
    "price_delta_15m_ws",
    "dexs_price_change_m5",
    "dexs_price_change_h1",
    "dexs_price_change_h6",
    "dexs_price_change_h24",
    "dexs_volume_m5",
    "dexs_volume_h1",
    "dexs_volume_h6",
    "dexs_volume_h24",
    "dexs_txns_m5_buys",
    "dexs_txns_m5_sells",
    "dexs_txns_h1_buys",
    "dexs_txns_h1_sells",
    "dexs_txns_h6_buys",
    "dexs_txns_h6_sells",
    "dexs_txns_h24_buys",
    "dexs_txns_h24_sells",
    "moralis_volume_5m",
    "moralis_volume_1h",
    "moralis_volume_6h",
    "moralis_volume_24h",
    "moralis_sell_volume_5m",
    "moralis_sell_volume_1h",
    "moralis_sell_volume_6h",
    "moralis_sell_volume_24h",
    "moralis_total_buyers_5m",
    "moralis_total_buyers_1h",
    "moralis_total_buyers_6h",
    "moralis_total_buyers_24h",
    "moralis_total_sellers_5m",
    "moralis_total_sellers_1h",
    "moralis_total_sellers_6h",
    "moralis_total_sellers_24h",
    "moralis_total_buys_5m",
    "moralis_total_buys_1h",
    "moralis_total_buys_6h",
    "moralis_total_buys_24h",
    "moralis_total_sells_5m",
    "moralis_total_sells_1h",
    "moralis_total_sells_6h",
    "moralis_total_sells_24h",
    "moralis_total_fdv",
    "moralis_total_holders",
    "moralis_holder_change_5min_chg",
    "moralis_holder_change_5min_pct",
    "moralis_holder_change_1h_chg",
    "moralis_holder_change_1h_pct",
    "moralis_holder_change_6h_chg",
    "moralis_holder_change_6h_pct",
    "moralis_holder_change_24h_chg",
    "moralis_holder_change_24h_pct",
    "moralis_holder_change_3d_chg",
    "moralis_holder_change_3d_pct",
    "moralis_holder_change_7d_chg",
    "moralis_holder_change_7d_pct",
    "moralis_holder_change_30d_chg",
    "moralis_holder_change_30d_pct",
    "moralis_holder_dist_whales",
    "moralis_holder_dist_sharks",
    "moralis_holder_dist_dolphins",
    "moralis_holder_dist_fish",
    "moralis_holder_dist_octopus",
    "moralis_holder_dist_crabs",
    "moralis_holder_dist_shrimps",
    "moralis_liquidity_usd",
    "dexs_liquidity_usd",
    "moralis_total_supply",
    "calculated_mcap_ws",
    "dexs_market_cap_reported",
    "dexs_fdv",
    "dexs_pair_age_mins",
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
    "percent_held_by_top_10_excl_lp",
    "percent_held_by_top_20_excl_lp",
    "Holder_1_Pct_Excl_LP",
    "Holder_2_Pct_Excl_LP",
    "Holder_3_Pct_Excl_LP",
    "Holder_4_Pct_Excl_LP",
    "Holder_5_Pct_Excl_LP",
    "Holder_6_Pct_Excl_LP",
    "Holder_7_Pct_Excl_LP",
    "Holder_8_Pct_Excl_LP",
    "Holder_9_Pct_Excl_LP",
    "Holder_10_Pct_Excl_LP",
]


def get_default_feature_params():
    params = {}
    for feature in ALL_FEATURE_NAMES:
        params[f"min_{feature}"] = None
        params[f"max_{feature}"] = None
    return params


# --- DATETIME HELPERS ---
# ... (parse_iso_to_datetime, datetime_to_iso_string remain the same) ...
def parse_iso_to_datetime(iso_str):
    if pd.isna(iso_str):
        return None
    if isinstance(iso_str, (datetime, pd.Timestamp)):
        dt_obj = (
            iso_str.to_pydatetime() if isinstance(iso_str, pd.Timestamp) else iso_str
        )
        return (
            dt_obj.replace(tzinfo=timezone.utc)
            if dt_obj.tzinfo is None
            else dt_obj.astimezone(timezone.utc)
        )
    iso_str = str(iso_str)
    if iso_str.endswith("Z"):
        iso_str = iso_str[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(iso_str)
    except ValueError:
        try:
            dt = datetime.strptime(iso_str, "%Y-%m-%dT%H:%M:%S.%f%z")
        except ValueError:
            try:
                dt = datetime.strptime(iso_str, "%Y-%m-%dT%H:%M:%S%z")
            except ValueError:
                return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


def datetime_to_iso_string(dt_obj):
    if pd.isna(dt_obj) or not isinstance(dt_obj, (datetime, pd.Timestamp)):
        return None
    dt_obj_py = dt_obj.to_pydatetime() if isinstance(dt_obj, pd.Timestamp) else dt_obj
    if dt_obj_py.tzinfo is None or dt_obj_py.tzinfo.utcoffset(dt_obj_py) is None:
        dt_obj_py = dt_obj_py.replace(tzinfo=timezone.utc)
    iso_str = dt_obj_py.isoformat(timespec="milliseconds")
    return iso_str[:-6] + "Z" if iso_str.endswith("+00:00") else iso_str


# --- DATA LOADING ---
# ... (load_local_data remains the same) ...
@st.cache_data
def load_local_data(_file_path_cache):
    try:
        if _file_path_cache.endswith(".csv"):
            df = pd.read_csv(_file_path_cache, dtype=str, low_memory=False)
        elif _file_path_cache.endswith(".xlsx"):
            df = pd.read_excel(_file_path_cache, dtype=str)
        else:
            st.error(f"Unsupported file format: {_file_path_cache}")
            return pd.DataFrame()
        required_cols = ["report_timestamp_utc", "token_mint", "current_usd_price_ws"]
        if not all(col in df.columns for col in required_cols):
            st.error(
                f"Missing required columns: {list(set(required_cols) - set(df.columns))}"
            )
            return pd.DataFrame()
        df["report_timestamp_utc"] = pd.to_datetime(
            df["report_timestamp_utc"], errors="coerce", utc=True
        )
        df = df.dropna(subset=["report_timestamp_utc"])
        if df.empty:
            st.warning("No valid timestamps after conversion.")
            return pd.DataFrame()
        cols_to_convert = list(set(ALL_FEATURE_NAMES + ["current_usd_price_ws"]))
        for col in cols_to_convert:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["current_usd_price_ws"])
        if df.empty:
            st.warning("No valid prices after conversion.")
            return pd.DataFrame()
        return df.set_index("report_timestamp_utc").sort_index()
    except FileNotFoundError:
        st.error(f"Data file not found: {_file_path_cache}")
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()


# --- Strategy Logic Functions ---
# ... (get_entry_signal_... functions remain the same) ...
def get_entry_signal_pf_dip_buy(df_token_window_strat, params_strat):
    monitoring_seconds = params_strat.get("SECONDS_TO_WAIT_BEFORE_BUY", 0)
    dip_pct = params_strat.get("DIP_PERCENTAGE_FROM_PEAK_TO_BUY")
    rec_pct = params_strat.get("MIN_RECOVERY_AFTER_DIP_PCT")
    if (
        dip_pct is None
        or not isinstance(dip_pct, (int, float))
        or rec_pct is None
        or not isinstance(rec_pct, (int, float))
        or df_token_window_strat.empty
    ):
        return None, None, None
    first_ts = df_token_window_strat.index.min()
    monitor_end_ts = first_ts + timedelta(seconds=monitoring_seconds)
    initial_data = df_token_window_strat.loc[
        df_token_window_strat.index <= monitor_end_ts
    ]
    if initial_data.empty or len(initial_data) < 2:
        return None, None, None
    peak_price = initial_data["current_usd_price_ws"].max()
    peak_ts_list = initial_data[
        initial_data["current_usd_price_ws"] == peak_price
    ].index
    if pd.isna(peak_price) or peak_price <= 1e-18 or peak_ts_list.empty:
        return None, None, None
    peak_ts = peak_ts_list[-1]
    target_dip_price = peak_price * (1 - dip_pct)
    data_after_peak = df_token_window_strat.loc[df_token_window_strat.index > peak_ts]
    if data_after_peak.empty:
        return None, None, None
    lowest_since_peak = None
    for ts, row in data_after_peak.iterrows():
        current_price = row.get("current_usd_price_ws")
        if current_price is None or pd.isna(current_price):
            continue
        current_price = float(current_price)
        if lowest_since_peak is None or current_price < lowest_since_peak:
            lowest_since_peak = current_price
        if lowest_since_peak is not None and lowest_since_peak <= target_dip_price:
            if current_price >= lowest_since_peak * (1 + rec_pct):
                return ts, current_price, row
    return None, None, None


def get_entry_signal_percent_down_buy(df_token_window_strat, params_strat):
    pct_down = params_strat.get("PERCENT_DOWN_TO_BUY_FROM_RECENT_HIGH")
    lookback_sec = params_strat.get("LOOKBACK_FOR_RECENT_HIGH_SECONDS")
    rec_pct = params_strat.get("MIN_RECOVERY_AFTER_PERCENT_DOWN_PCT")
    wait_sec = params_strat.get("SECONDS_TO_WAIT_BEFORE_BUY", 5)
    price_col, vel_col = "current_usd_price_ws", "price_velocity_30s_pct"
    if (
        pct_down is None
        or not isinstance(pct_down, (int, float))
        or lookback_sec is None
        or not isinstance(lookback_sec, (int, float))
        or lookback_sec <= 0
        or rec_pct is None
        or not isinstance(rec_pct, (int, float))
        or wait_sec is None
        or not isinstance(wait_sec, (int, float))
        or wait_sec < 0
        or df_token_window_strat.empty
        or price_col not in df_token_window_strat.columns
    ):
        return None, None, None
    first_ts = df_token_window_strat.index.min()
    eval_start_ts = first_ts + timedelta(seconds=(wait_sec + lookback_sec))
    for ts, row in df_token_window_strat.loc[
        df_token_window_strat.index >= eval_start_ts
    ].iterrows():
        current_price = row.get(price_col)
        if current_price is None or pd.isna(current_price):
            continue
        current_price = float(current_price)
        lookback_start_ts = ts - timedelta(seconds=lookback_sec)
        lookback_data = df_token_window_strat.loc[
            (df_token_window_strat.index >= lookback_start_ts)
            & (df_token_window_strat.index < ts)
        ]
        if lookback_data.empty or price_col not in lookback_data.columns:
            continue
        recent_high = lookback_data[price_col].max()
        if pd.isna(recent_high) or recent_high <= 1e-18:
            continue
        target_buy_price = recent_high * (1 - pct_down)
        if current_price <= target_buy_price:
            current_vel = row.get(vel_col, 0.0)
            current_vel = 0.0 if pd.isna(current_vel) else float(current_vel)
            if current_vel >= (rec_pct / 10.0):
                return ts, current_price, row
    return None, None, None


def get_entry_signal_scalp(df_token_window_strat, params_strat):
    wait_sec = params_strat.get("SECONDS_TO_WAIT_BEFORE_BUY", 5)
    price_col = "current_usd_price_ws"
    if (
        df_token_window_strat.empty
        or not isinstance(df_token_window_strat.index, pd.DatetimeIndex)
        or price_col not in df_token_window_strat.columns
    ):
        return None, None, None
    first_ts = df_token_window_strat.index.min()
    decision_ts_target = first_ts + timedelta(seconds=wait_sec)
    candidates = df_token_window_strat.loc[
        df_token_window_strat.index >= decision_ts_target
    ]
    if candidates.empty:
        return None, None, None
    entry_row = candidates.iloc[0]
    entry_price = entry_row.get(price_col)
    if entry_price is None or pd.isna(entry_price):
        return None, None, None
    return entry_row.name, float(entry_price), entry_row


def get_entry_signal_fibonacci_proxy(df_token_window_strat, params_strat):
    lookback_sec = params_strat.get("LOOKBACK_FOR_SWING_HIGH_LOW_SECONDS", 120)
    fib_level = params_strat.get("FIB_ENTRY_LEVEL_PCT_DOWN_FROM_HIGH", 0.618)
    rec_pct = params_strat.get("MIN_RECOVERY_AFTER_FIB_PCT", 0.01)
    wait_sec = params_strat.get("SECONDS_TO_WAIT_BEFORE_BUY", 10)
    price_col, vel_col = "current_usd_price_ws", "price_velocity_30s_pct"
    if (
        lookback_sec is None
        or not isinstance(lookback_sec, (int, float))
        or lookback_sec <= 0
        or fib_level is None
        or not isinstance(fib_level, (int, float))
        or rec_pct is None
        or not isinstance(rec_pct, (int, float))
        or wait_sec is None
        or not isinstance(wait_sec, (int, float))
        or wait_sec < 0
        or df_token_window_strat.empty
        or price_col not in df_token_window_strat.columns
    ):
        return None, None, None
    first_ts = df_token_window_strat.index.min()
    eval_start_ts = first_ts + timedelta(seconds=(wait_sec + lookback_sec))
    for ts, row in df_token_window_strat.loc[
        df_token_window_strat.index >= eval_start_ts
    ].iterrows():
        current_price = row.get(price_col)
        if current_price is None or pd.isna(current_price):
            continue
        current_price = float(current_price)
        lookback_start_ts = ts - timedelta(seconds=lookback_sec)
        lookback_data = df_token_window_strat.loc[
            (df_token_window_strat.index >= lookback_start_ts)
            & (df_token_window_strat.index < ts)
        ]
        if (
            lookback_data.empty
            or len(lookback_data) < 2
            or price_col not in lookback_data.columns
        ):
            continue
        swing_high = lookback_data[price_col].max()
        if pd.isna(swing_high) or swing_high <= 1e-18:
            continue
        target_entry = swing_high * (1 - fib_level)
        if current_price <= target_entry:
            current_vel = row.get(vel_col, 0.0)
            current_vel = 0.0 if pd.isna(current_vel) else float(current_vel)
            if current_vel >= (rec_pct / 10.0):
                return ts, current_price, row
    return None, None, None


# --- MODIFIED run_backtest ---
def run_backtest(
    all_price_data_df,
    strategy_config,
    local_data_window_minutes_config,
    first_timestamps_series,
):
    strategy_params = strategy_config["params"]
    strategy_name = strategy_config["name"]
    base_strategy_type = strategy_params.get("strategy_type_for_logic", "PF_DipBuy")
    seconds_to_hold = strategy_params.get("SECONDS_TO_HOLD_BEFORE_SELL", 600)
    tp_percentage = strategy_params.get("TAKE_PROFIT_PERCENTAGE", 0.50)
    sl_percentage = strategy_params.get("STOP_LOSS_PERCENTAGE", 0.10)
    trailing_stop_loss_pct = strategy_params.get("TRAILING_STOP_LOSS_PCT")

    rebalance_enabled = strategy_params.get("REBALANCE_ENABLED", False)
    if rebalance_enabled:
        start_buy_usd = strategy_params.get("REBALANCE_START_BUY_USD", 50.0)
        cap_buy_usd = strategy_params.get("REBALANCE_CAP_BUY_USD", 100.0)
        win_increase_pct = strategy_params.get("REBALANCE_WIN_INCREASE_PCT", 0.40)
        loss_decrease_pct = strategy_params.get("REBALANCE_LOSS_DECREASE_PCT", 0.20)
        current_investment_amount = start_buy_usd
    else:
        fixed_investment_usd = strategy_params.get(
            "SIMULATED_INVESTMENT_PER_TRADE_USD", 100.0
        )
        current_investment_amount = fixed_investment_usd
        cap_buy_usd = float("inf")  # Not used but kept for consistency
        win_increase_pct = 0  # Not used
        loss_decrease_pct = 0  # Not used

    min_mcap_grad_est = strategy_params.get("MIN_MCAP_USD_AT_GRADUATION_ESTIMATED")
    max_mcap_grad_est = strategy_params.get("MAX_MCAP_USD_AT_GRADUATION_ESTIMATED")
    # RECENT_TOKENS_TO_BACKTEST_COUNT is a global const

    if all_price_data_df.empty or "token_mint" not in all_price_data_df.columns:
        return []

    # Use the passed 'first_timestamps_series'
    if first_timestamps_series is None or first_timestamps_series.empty:
        # This should be caught before calling the worker ideally
        print(f"Warning for {strategy_name}: first_timestamps_series is empty.")
        return []

    tokens_to_backtest = first_timestamps_series.head(
        RECENT_TOKENS_TO_BACKTEST_COUNT
    ).index.tolist()

    if not tokens_to_backtest:
        return []

    potential_trades = []
    # Filter data once for all selected tokens for this backtest run
    all_data_for_selected_tokens = all_price_data_df[
        all_price_data_df["token_mint"].isin(tokens_to_backtest)
    ].copy()  # .copy() to avoid SettingWithCopyWarning later

    if all_data_for_selected_tokens.empty:
        return []

    # --- The rest of the run_backtest function remains the same as in the original file ---
    # ... (loops through tokens_to_backtest, calls signal functions, simulates trades) ...
    # --- Ensure all DataFrame operations use .copy() if modifying slices to avoid SettingWithCopyWarning ---
    for i_token_loop, token_address in enumerate(tokens_to_backtest):
        # Get all data points for this specific token from the pre-filtered DataFrame
        token_data_points_full = all_data_for_selected_tokens[
            all_data_for_selected_tokens["token_mint"] == token_address
        ]  # No .copy() needed here as it's a slice for reading, but subsequent modifications might need it.

        if token_data_points_full.empty:
            continue

        token_symbol = token_address[:6]  # Default symbol
        if (
            "symbol" in token_data_points_full.columns
            and not token_data_points_full["symbol"].empty
        ):
            first_valid_symbol = (
                token_data_points_full["symbol"].dropna().iloc[0]
                if not token_data_points_full["symbol"].dropna().empty
                else None
            )
            if first_valid_symbol:
                token_symbol = str(first_valid_symbol)[:10]

        token_first_timestamp_dt = token_data_points_full.index.min()
        if pd.isna(token_first_timestamp_dt):
            continue

        data_window_end_time_dt = token_first_timestamp_dt + timedelta(
            minutes=local_data_window_minutes_config
        )

        # Ensure df_token_window_for_strat is a copy if it will be modified or passed around where modifications might occur
        df_token_window_for_strat = token_data_points_full.loc[
            token_first_timestamp_dt:data_window_end_time_dt
        ].copy()

        if df_token_window_for_strat.empty:
            continue

        # MCAP Check
        estimated_fdv_usd = None
        mcap_passed = True
        if min_mcap_grad_est is not None or max_mcap_grad_est is not None:
            # Check if the DataFrame is not empty and has the price column
            if (
                df_token_window_for_strat.empty
                or "current_usd_price_ws" not in df_token_window_for_strat.columns
                or pd.isna(
                    df_token_window_for_strat.iloc[0].get("current_usd_price_ws")
                )
            ):
                mcap_passed = False
            else:
                first_price_val = df_token_window_for_strat.iloc[0].get(
                    "current_usd_price_ws"
                )
                if first_price_val is not None and not pd.isna(first_price_val):
                    try:
                        # Simplified MCAP estimation, assuming 1B supply for FDV proxy if no supply data used
                        # This should ideally use actual supply data if available in df_token_window_for_strat
                        # For now, using a fixed multiplier if 'moralis_total_supply' isn't directly used or reliable
                        # This part needs to align with how MCAP is actually determined for strategies
                        total_supply_proxy = 1_000_000_000  # Proxy
                        first_supply_val = df_token_window_for_strat.iloc[0].get(
                            "moralis_total_supply"
                        )
                        if (
                            first_supply_val is not None
                            and not pd.isna(first_supply_val)
                            and float(first_supply_val) > 0
                        ):
                            total_supply_proxy = float(first_supply_val)

                        estimated_fdv_usd = total_supply_proxy * float(first_price_val)

                    except (ValueError, TypeError):
                        estimated_fdv_usd = None  # Could not calculate

                if min_mcap_grad_est is not None and (
                    estimated_fdv_usd is None or estimated_fdv_usd < min_mcap_grad_est
                ):
                    mcap_passed = False
                if max_mcap_grad_est is not None and (
                    estimated_fdv_usd is None or estimated_fdv_usd > max_mcap_grad_est
                ):
                    mcap_passed = False

        if not mcap_passed:
            continue

        # Signal Generation
        buy_signal_time, buy_signal_price, buy_decision_data_point = None, None, None
        try:
            if base_strategy_type == "PF_DipBuy":
                buy_signal_time, buy_signal_price, buy_decision_data_point = (
                    get_entry_signal_pf_dip_buy(
                        df_token_window_for_strat, strategy_params
                    )
                )
            elif base_strategy_type == "PercentDownBuy":
                buy_signal_time, buy_signal_price, buy_decision_data_point = (
                    get_entry_signal_percent_down_buy(
                        df_token_window_for_strat, strategy_params
                    )
                )
            elif base_strategy_type == "Scalp":
                buy_signal_time, buy_signal_price, buy_decision_data_point = (
                    get_entry_signal_scalp(df_token_window_for_strat, strategy_params)
                )
            elif base_strategy_type == "FibonacciProxy":
                buy_signal_time, buy_signal_price, buy_decision_data_point = (
                    get_entry_signal_fibonacci_proxy(
                        df_token_window_for_strat, strategy_params
                    )
                )
            else:
                # Should not happen if strategy_type_for_logic is validated
                continue
        except Exception as e_signal:
            # print(f"Error in signal generation for {strategy_name} on {token_address}: {e_signal}") # For worker debug
            continue  # Skip this token for this strategy if signal generation fails

        if buy_decision_data_point is None:  # No signal or invalid signal
            continue

        # Feature Checks
        passed_all_feature_checks = True
        exclude_from_filter_check = [
            "MIN_MCAP_USD_AT_GRADUATION_ESTIMATED",
            "MAX_MCAP_USD_AT_GRADUATION_ESTIMATED",
            "SECONDS_TO_WAIT_BEFORE_BUY",
            "DIP_PERCENTAGE_FROM_PEAK_TO_BUY",
            "MIN_RECOVERY_AFTER_DIP_PCT",
            "SECONDS_TO_HOLD_BEFORE_SELL",
            "TAKE_PROFIT_PERCENTAGE",
            "STOP_LOSS_PERCENTAGE",
            "SIMULATED_INVESTMENT_PER_TRADE_USD",
            "TRAILING_STOP_LOSS_PCT",
            "strategy_type_for_logic",
            "PERCENT_DOWN_TO_BUY_FROM_RECENT_HIGH",
            "LOOKBACK_FOR_RECENT_HIGH_SECONDS",
            "MIN_RECOVERY_AFTER_PERCENT_DOWN_PCT",
            "LOOKBACK_FOR_SWING_HIGH_LOW_SECONDS",
            "FIB_ENTRY_LEVEL_PCT_DOWN_FROM_HIGH",
            "MIN_RECOVERY_AFTER_FIB_PCT",
            "REBALANCE_ENABLED",
            "REBALANCE_START_BUY_USD",
            "REBALANCE_CAP_BUY_USD",
            "REBALANCE_WIN_INCREASE_PCT",
            "REBALANCE_LOSS_DECREASE_PCT",
        ]

        for param_key, required_value in strategy_params.items():
            if required_value is None:
                continue  # Skip if no constraint

            feature_name, is_min_check, is_max_check = None, False, False
            if param_key.startswith("min_"):
                feature_name, is_min_check = param_key[4:], True
            elif param_key.startswith("max_"):
                feature_name, is_max_check = param_key[4:], True

            if feature_name and feature_name not in exclude_from_filter_check:
                # buy_decision_data_point is a pd.Series here, use .get()
                feature_value_in_data = buy_decision_data_point.get(feature_name)

                if feature_value_in_data is None or pd.isna(feature_value_in_data):
                    passed_all_feature_checks = False
                    break

                try:
                    actual_value_num, required_value_num = float(
                        feature_value_in_data
                    ), float(required_value)
                    if (is_min_check and actual_value_num < required_value_num) or (
                        is_max_check and actual_value_num > required_value_num
                    ):
                        passed_all_feature_checks = False
                        break
                except (ValueError, TypeError):
                    passed_all_feature_checks = False
                    break  # Type error in comparison

        if not passed_all_feature_checks:
            continue

        # Find actual entry point in data (closest point at or after signal time)
        entry_point_candidates = df_token_window_for_strat.loc[
            df_token_window_for_strat.index >= buy_signal_time
        ]
        if entry_point_candidates.empty:
            continue

        buy_data_actual = entry_point_candidates.iloc[
            0
        ]  # The first data point at or after signal
        actual_buy_time_dt_final = buy_data_actual.name  # This is the timestamp (index)
        buy_price_final = buy_data_actual.get("current_usd_price_ws")

        if (
            buy_price_final is None
            or pd.isna(buy_price_final)
            or buy_price_final <= 1e-18
        ):  # Ensure valid price
            continue
        buy_price_final = float(buy_price_final)

        potential_trades.append(
            {
                "token_address": token_address,
                "token_symbol": token_symbol,
                "graduated_at": token_first_timestamp_dt,
                "estimated_fdv_at_graduation_usd": estimated_fdv_usd,
                "actual_buy_time": actual_buy_time_dt_final,
                "actual_buy_price": buy_price_final,
                "token_window_data": df_token_window_for_strat,  # Pass the window for this token for sell simulation
            }
        )

    # Sort potential trades by buy time before simulating sells if rebalancing depends on order
    if not potential_trades:
        return []

    potential_trades.sort(key=lambda x: x["actual_buy_time"])

    completed_trades = []
    # current_investment_amount is initialized at the start of run_backtest

    for i, trade_candidate in enumerate(potential_trades):
        # Extract trade details
        token_address = trade_candidate["token_address"]
        token_symbol = trade_candidate["token_symbol"]
        graduated_at = trade_candidate["graduated_at"]
        estimated_fdv_at_graduation_usd = trade_candidate[
            "estimated_fdv_at_graduation_usd"
        ]
        actual_buy_time_dt = trade_candidate["actual_buy_time"]
        buy_price = trade_candidate["actual_buy_price"]
        # IMPORTANT: Use the specific token_window_data for this trade for sell simulation
        token_window_data_for_sell_sim = trade_candidate["token_window_data"]

        investment_for_this_trade = (
            current_investment_amount  # Use the current rebalanced/fixed amount
        )
        if (
            investment_for_this_trade is None
            or not isinstance(investment_for_this_trade, (int, float))
            or investment_for_this_trade <= 0
        ):
            # This should ideally not happen if initialized correctly
            continue

        # Calculate TP/SL/Hold Time based on actual buy price and time
        tp_price_calc = buy_price * (1 + tp_percentage)
        sl_price_calc = buy_price * (1 - sl_percentage)
        if sl_price_calc <= 0 and buy_price > 0:
            sl_price_calc = buy_price * 0.001  # Safety net for SL

        max_hold_time_dt_calc = actual_buy_time_dt + timedelta(seconds=seconds_to_hold)

        # Simulate sell logic using data *after* the buy time from the token's specific window
        exit_simulation_data = token_window_data_for_sell_sim.loc[
            (token_window_data_for_sell_sim.index > actual_buy_time_dt)
        ].copy()  # .copy() here

        # Find the data point at max_hold_time_dt_calc using asof
        # Ensure the index is sorted for asof to work correctly (should be by data loading)
        point_at_max_hold_time_row = None
        if not token_window_data_for_sell_sim.index.is_monotonic_increasing:
            # This should not happen if data is sorted at load time
            # print(f"Warning: Index not monotonic for {token_address}, re-sorting for asof.")
            token_window_data_for_sell_sim_sorted = (
                token_window_data_for_sell_sim.sort_index()
            )
            point_at_max_hold_time_row = token_window_data_for_sell_sim_sorted.asof(
                max_hold_time_dt_calc
            )
        else:
            point_at_max_hold_time_row = token_window_data_for_sell_sim.asof(
                max_hold_time_dt_calc
            )

        sell_price, sell_time_dt, exit_reason = None, None, None
        highest_price_since_buy = buy_price
        current_tsl_price = 0.0  # Initialize TSL price

        if (
            trailing_stop_loss_pct is not None
            and isinstance(trailing_stop_loss_pct, (int, float))
            and trailing_stop_loss_pct > 0
            and buy_price > 0
        ):
            current_tsl_price = highest_price_since_buy * (1 - trailing_stop_loss_pct)
            if sl_price_calc > 0:  # Ensure TSL isn't below hard SL
                current_tsl_price = max(current_tsl_price, sl_price_calc)

        if not exit_simulation_data.empty:
            for price_time_iter, price_point in exit_simulation_data.iterrows():
                current_price_iter = price_point.get("current_usd_price_ws")
                if current_price_iter is None or pd.isna(current_price_iter):
                    continue
                current_price_iter = float(current_price_iter)

                # Update Trailing SL if active
                if trailing_stop_loss_pct is not None and trailing_stop_loss_pct > 0:
                    if current_price_iter > highest_price_since_buy:
                        highest_price_since_buy = current_price_iter
                        new_tsl_val = highest_price_since_buy * (
                            1 - trailing_stop_loss_pct
                        )
                        if sl_price_calc > 0:  # Ensure TSL isn't below hard SL
                            current_tsl_price = max(sl_price_calc, new_tsl_val)
                        else:  # If hard SL is 0 or negative, just use new TSL
                            current_tsl_price = new_tsl_val

                # Check Exit Conditions
                if current_price_iter >= tp_price_calc:
                    sell_price, sell_time_dt, exit_reason = (
                        current_price_iter,
                        price_time_iter,
                        "TP",
                    )
                    break
                if current_price_iter <= sl_price_calc:
                    sell_price, sell_time_dt, exit_reason = (
                        current_price_iter,
                        price_time_iter,
                        "SL",
                    )
                    break
                if (
                    trailing_stop_loss_pct is not None
                    and trailing_stop_loss_pct > 0
                    and current_tsl_price > 1e-9
                    and current_price_iter <= current_tsl_price
                ):  # current_tsl_price must be meaningful
                    sell_price, sell_time_dt, exit_reason = (
                        current_price_iter,
                        price_time_iter,
                        "TrailingSL",
                    )
                    break

                if (
                    price_time_iter >= max_hold_time_dt_calc
                ):  # Check if current point IS the time exit point or later
                    sell_price, sell_time_dt, exit_reason = (
                        current_price_iter,
                        price_time_iter,
                        "Time Exit",
                    )
                    break

        # If loop finished without an explicit exit, handle Time Exit or Window End Exit
        if exit_reason is None:
            if (
                point_at_max_hold_time_row is not None
                and not point_at_max_hold_time_row.empty
                and point_at_max_hold_time_row.name >= actual_buy_time_dt
            ):  # Ensure asof point is after buy
                sell_price_val = point_at_max_hold_time_row.get("current_usd_price_ws")
                if sell_price_val is not None and not pd.isna(sell_price_val):
                    sell_price, sell_time_dt, exit_reason = (
                        float(sell_price_val),
                        point_at_max_hold_time_row.name,
                        "Time Exit",
                    )
                # else: No valid price at hold time, might fall to window end or skip

            # If still no exit, and Time Exit didn't set one (e.g. price was NaN at hold time point)
            # Fallback to last available point if window ends before explicit Time Exit point or if asof point was invalid
            if exit_reason is None and not exit_simulation_data.empty:
                # Check if the last point is a valid exit (e.g. if hold time was beyond data window)
                last_point_in_data = exit_simulation_data.iloc[-1]
                if (
                    last_point_in_data.name >= actual_buy_time_dt
                ):  # Ensure it's after buy
                    sell_price_val = last_point_in_data.get("current_usd_price_ws")
                    if sell_price_val is not None and not pd.isna(sell_price_val):
                        # Only use Window End Exit if max_hold_time_dt_calc was indeed beyond this last point's time
                        if max_hold_time_dt_calc > last_point_in_data.name:
                            sell_price, sell_time_dt, exit_reason = (
                                float(sell_price_val),
                                last_point_in_data.name,
                                "Window End Exit",
                            )
                        # If Time Exit should have occurred based on last_point but wasn't caught due to loop structure, correct it
                        elif (
                            exit_reason is None
                            and last_point_in_data.name >= max_hold_time_dt_calc
                        ):
                            sell_price, sell_time_dt, exit_reason = (
                                float(sell_price_val),
                                last_point_in_data.name,
                                "Time Exit (at window end)",
                            )

        if (
            sell_price is None or sell_time_dt is None or buy_price <= 0
        ):  # Check buy_price too
            continue  # Cannot complete trade if no valid sell or buy price

        pnl_percentage_calc = (sell_price - buy_price) / buy_price
        pnl_usd_calc = pnl_percentage_calc * investment_for_this_trade

        completed_trades.append(
            {
                "trade_id": f"{strategy_name}_{token_address[:6]}_{i}",  # i is from enumerate(potential_trades)
                "strategy_name": strategy_name,
                "token_symbol": token_symbol,
                "token_address": token_address,
                "graduated_at": graduated_at,
                "estimated_fdv_at_graduation_usd": (
                    estimated_fdv_at_graduation_usd
                    if "estimated_fdv_at_graduation_usd" in locals()
                    else estimated_fdv_usd
                ),  # Ensure var name consistency
                "buy_time": actual_buy_time_dt,
                "buy_price": buy_price,
                "sell_time": sell_time_dt,
                "sell_price": sell_price,
                "tp_level": tp_price_calc,
                "sl_level": sl_price_calc,
                "exit_reason": exit_reason,
                "pnl_percentage": pnl_percentage_calc,
                "pnl_usd": pnl_usd_calc,
                "investment_usd": investment_for_this_trade,
                "base_strategy_type": base_strategy_type,
            }
        )

        # Rebalance logic for next trade *of this strategy backtest*
        if rebalance_enabled:
            if pnl_usd_calc > 0:
                current_investment_amount *= 1 + win_increase_pct
            elif pnl_usd_calc < 0:
                current_investment_amount *= 1 - loss_decrease_pct

            if (
                cap_buy_usd is not None
                and isinstance(cap_buy_usd, (int, float))
                and cap_buy_usd > 0
            ):  # Check cap_buy_usd
                current_investment_amount = min(current_investment_amount, cap_buy_usd)
            current_investment_amount = max(
                current_investment_amount, 1.0
            )  # Ensure investment doesn't go to 0 or negative

    return completed_trades


# --- Worker function for multiprocessing ---
def run_backtest_worker(args):
    (
        all_price_data_df_global,
        temp_strat_config_main,
        data_window_min_config_val,
        first_timestamps_series_for_run_val,
        strategy_name_candidate_val,  # Passed for context
        selected_strategy_type_val,  # Passed for context
        iter_num_val,  # Passed for context (original iteration number)
    ) = args

    # iter_num_val is the global iteration number for this specific strategy
    # For logging, it's better to use this specific iter_num_val
    log_msg_worker = f"Iter {iter_num_val + 1} ({selected_strategy_type_val}):"

    executed_trades_list = []
    metrics_dict = None

    try:
        executed_trades_list = run_backtest(
            all_price_data_df_global,
            temp_strat_config_main,
            data_window_min_config_val,
            first_timestamps_series_for_run_val,
        )

        if executed_trades_list:  # Check if list is not empty
            trades_df_candidate_worker = pd.DataFrame(executed_trades_list)
            if not trades_df_candidate_worker.empty:
                metrics_dict = calculate_strategy_metrics(trades_df_candidate_worker)
                log_msg_worker += (
                    f" Tr:{metrics_dict['trades_count']}, PNL:${metrics_dict['total_pnl_usd']:.0f}, "
                    f"WR:{metrics_dict['win_rate']:.0f}%, "
                    f"AvgInv:${metrics_dict.get('average_investment_usd', 0.0):.0f}, "  # Use .get for safety
                    f"FinInv:${metrics_dict.get('final_investment_usd', 0.0):.0f}, "  # Use .get for safety
                    f"MaxLossStrk:{metrics_dict['max_consecutive_losses']}."
                )
            else:  # List was not empty, but DataFrame became empty (e.g. all dicts were bad)
                log_msg_worker += " No valid trades executed (empty DataFrame)."
                executed_trades_list = []
        else:  # Initial list from run_backtest was empty
            log_msg_worker += " No trades executed (empty list from backtest)."
            executed_trades_list = []

        return (
            executed_trades_list,
            metrics_dict,
            log_msg_worker,
            temp_strat_config_main,  # Original config for reference
            temp_strat_config_main["params"],  # For diversity check
            selected_strategy_type_val,
            iter_num_val,
        )
    except Exception as e_worker:
        tb_str = traceback.format_exc()
        log_msg_worker += f" CRITICAL Error in backtest worker: {type(e_worker).__name__} - {e_worker}. Traceback: {tb_str}"
        # This print will go to the console of the Streamlit app server if workers are local
        print(f"WORKER PID {os.getpid()} ERROR: {log_msg_worker}")
        # Return None for trades/metrics to indicate failure
        return (
            None,
            None,
            log_msg_worker,
            temp_strat_config_main,
            temp_strat_config_main["params"],
            selected_strategy_type_val,
            iter_num_val,
        )


# --- Parameter Generation & Metrics Calculation ---
# ... (generate_random_params, calculate_max_consecutive_losses, calculate_strategy_metrics, check_diversity_multistrat, prepare_strategy_for_json remain the same) ...
def generate_random_params(param_space_config_input):
    params = {}
    for p_name, p_config in param_space_config_input.items():
        try:
            param_type = p_config.get("type")
            if param_type is None:
                params[p_name] = None
                continue
            if param_type == "int":
                p_min, p_max, p_step = (
                    p_config.get("min"),
                    p_config.get("max"),
                    p_config.get("step"),
                )
                if (
                    not all(isinstance(v, int) for v in [p_min, p_max, p_step])
                    or p_step <= 0
                    or p_max < p_min
                ):
                    params[p_name] = None
                    continue
                params[p_name] = random.randrange(p_min, p_max + p_step, p_step)
            elif param_type == "float":
                p_min, p_max, p_step = (
                    p_config.get("min"),
                    p_config.get("max"),
                    p_config.get("step"),
                )
                if (
                    not all(isinstance(v, (int, float)) for v in [p_min, p_max, p_step])
                    or p_max < p_min
                ):
                    params[p_name] = None
                    continue
                if p_step <= 0:
                    choices = [float(p_min)] if p_min == p_max else []
                else:
                    diff = p_max - p_min
                    tolerance = p_step * 1e-9
                    if diff >= 0:
                        num_steps = (
                            int(round(diff / p_step)) + 1
                            if abs(diff / p_step - round(diff / p_step)) < tolerance
                            else int(diff / p_step) + 1
                        )
                    else:
                        num_steps = 1
                    if num_steps < 1:
                        num_steps = 1
                    try:
                        choices = np.linspace(p_min, p_max, num_steps).tolist()
                    except Exception:
                        choices = []
                params[p_name] = round(random.choice(choices), 4) if choices else None
            elif param_type in ["int_choice", "float_choice", "bool_choice"]:
                p_options = p_config.get("options")
                if not isinstance(p_options, list) or not p_options:
                    params[p_name] = None
                    continue
                params[p_name] = random.choice(p_options)
            else:
                params[p_name] = None
        except Exception:
            params[p_name] = None
    return params


def calculate_max_consecutive_losses(trades_df_input):
    if trades_df_input.empty:
        return 0
    max_streak = current_streak = 0
    trades_df_sorted = trades_df_input.sort_values(by="sell_time").copy()
    for pnl in trades_df_sorted["pnl_usd"]:
        if pd.isna(pnl) or pnl <= 0:
            current_streak += 1
        else:
            max_streak = max(max_streak, current_streak)
            current_streak = 0
    return max(max_streak, current_streak)


def calculate_strategy_metrics(trades_df_input):
    trades_df_sorted = trades_df_input.sort_values(by="sell_time").copy()
    if trades_df_sorted.empty:
        return {
            "total_pnl_usd": 0.0,
            "win_rate": 0.0,
            "trades_count": 0,
            "max_drawdown_usd": 0.0,
            "avg_profit_per_trade": 0.0,
            "rr_ratio": 0.0,
            "avg_hold_duration_seconds": 0.0,
            "max_consecutive_losses": 0,
            "average_investment_usd": 0.0,
            "final_investment_usd": 0.0,
        }
    trades_count_val = len(trades_df_sorted)
    total_pnl_usd_val = trades_df_sorted["pnl_usd"].sum()
    valid_pnl_trades = trades_df_sorted.dropna(subset=["pnl_usd"]).copy()
    profitable_trades_df_val = valid_pnl_trades[valid_pnl_trades["pnl_usd"] > 0].copy()
    total_valid_trades_for_wr = len(valid_pnl_trades)
    win_rate_val = (
        (len(profitable_trades_df_val) / total_valid_trades_for_wr) * 100
        if total_valid_trades_for_wr > 0
        else 0.0
    )
    max_drawdown_usd_val = 0.0
    if trades_count_val > 0:
        trades_for_drawdown = valid_pnl_trades.sort_values(by="sell_time").copy()
        if not trades_for_drawdown.empty:
            trades_for_drawdown["cumulative_pnl_usd"] = trades_for_drawdown[
                "pnl_usd"
            ].cumsum()
            trades_for_drawdown["peak_pnl_usd"] = trades_for_drawdown[
                "cumulative_pnl_usd"
            ].cummax()
            trades_for_drawdown["drawdown_usd"] = (
                trades_for_drawdown["peak_pnl_usd"]
                - trades_for_drawdown["cumulative_pnl_usd"]
            )
            max_drawdown_usd_val = trades_for_drawdown["drawdown_usd"].max()
    avg_profit_val = (
        profitable_trades_df_val["pnl_usd"].mean()
        if not profitable_trades_df_val.empty
        else 0.0
    )
    loss_making_trades_df_val = valid_pnl_trades[valid_pnl_trades["pnl_usd"] < 0].copy()
    avg_loss_val = (
        loss_making_trades_df_val["pnl_usd"].mean()
        if not loss_making_trades_df_val.empty
        else 0.0
    )
    rr_ratio_val = 0.0
    if avg_profit_val > 0:
        if avg_loss_val < 0:
            rr_ratio_val = (
                abs(avg_profit_val / avg_loss_val)
                if abs(avg_loss_val) > 1e-9
                else float("inf")
            )
        else:
            rr_ratio_val = float("inf")
    avg_profit_per_trade_val = (
        total_pnl_usd_val / trades_count_val if trades_count_val > 0 else 0.0
    )
    avg_hold_duration_seconds_val = 0.0
    if (
        "buy_time" in trades_df_sorted.columns
        and "sell_time" in trades_df_sorted.columns
        and trades_count_val > 0
    ):
        buy_times = pd.to_datetime(
            trades_df_sorted["buy_time"], errors="coerce", utc=True
        )
        sell_times = pd.to_datetime(
            trades_df_sorted["sell_time"], errors="coerce", utc=True
        )
        valid_times_idx = (
            buy_times.notna() & sell_times.notna() & (sell_times >= buy_times)
        )
        if valid_times_idx.any():
            hold_durations = (
                sell_times[valid_times_idx] - buy_times[valid_times_idx]
            ).dt.total_seconds()
            avg_hold_duration_seconds_val = (
                hold_durations.mean() if not hold_durations.empty else 0.0
            )
    max_consecutive_losses_val = calculate_max_consecutive_losses(trades_df_input)
    average_investment_usd = (
        trades_df_sorted["investment_usd"].mean() if trades_count_val > 0 else 0.0
    )
    final_investment_usd = (
        trades_df_sorted["investment_usd"].iloc[-1] if trades_count_val > 0 else 0.0
    )
    return {
        "total_pnl_usd": total_pnl_usd_val,
        "win_rate": win_rate_val,
        "trades_count": trades_count_val,
        "max_drawdown_usd": max_drawdown_usd_val,
        "avg_profit_per_trade": avg_profit_per_trade_val,
        "rr_ratio": rr_ratio_val,
        "avg_hold_duration_seconds": avg_hold_duration_seconds_val,
        "max_consecutive_losses": max_consecutive_losses_val,
        "average_investment_usd": average_investment_usd,
        "final_investment_usd": final_investment_usd,
    }


def check_diversity_multistrat(
    new_strategy_params_input, existing_strategies_data_input, thresholds_input
):
    if not existing_strategies_data_input:
        return True
    new_strat_type = new_strategy_params_input.get("strategy_type_for_logic")
    for existing_data_item in existing_strategies_data_input:
        existing_params_item = existing_data_item["params"]
        existing_strat_type = existing_params_item.get("strategy_type_for_logic")
        if new_strat_type != existing_strat_type:
            continue
        is_different_on_params = False
        for param_key_iter, diff_threshold_iter in thresholds_input.items():
            if param_key_iter == "strategy_type_for_logic":
                continue
            new_val_iter, existing_val_iter = new_strategy_params_input.get(
                param_key_iter
            ), existing_params_item.get(param_key_iter)
            if (new_val_iter is None) != (existing_val_iter is None):
                is_different_on_params = True
                break
            if new_val_iter is None:
                continue
            if isinstance(new_val_iter, bool):
                if new_val_iter != existing_val_iter:
                    is_different_on_params = True
                    break
                else:
                    continue
            if isinstance(new_val_iter, (int, float)) and isinstance(
                existing_val_iter, (int, float)
            ):
                if (
                    diff_threshold_iter is None
                    or not isinstance(diff_threshold_iter, (int, float))
                    or diff_threshold_iter < 0
                ):
                    continue
                if abs(new_val_iter - existing_val_iter) > diff_threshold_iter:
                    is_different_on_params = True
                    break
            elif new_val_iter != existing_val_iter:
                is_different_on_params = True
                break
        if not is_different_on_params:
            return False
    return True


def prepare_strategy_for_json(strategy_data):
    serializable_params = {}
    for k, v in strategy_data["params"].items():
        if isinstance(v, (np.int64, np.int32)):
            serializable_params[k] = int(v)
        elif isinstance(v, (np.float64, np.float32)):
            serializable_params[k] = None if pd.isna(v) else float(v)
        elif isinstance(v, pd.Timestamp):
            serializable_params[k] = datetime_to_iso_string(v)
        else:
            serializable_params[k] = v
    serializable_metrics = {}
    for k, v in strategy_data["metrics"].items():
        if isinstance(v, (np.int64, np.int32)):
            serializable_metrics[k] = int(v)
        elif isinstance(v, (np.float64, np.float32)):
            serializable_metrics[k] = None if pd.isna(v) else float(v)
        else:
            serializable_metrics[k] = v
    return {
        "name_descriptive": strategy_data.get("name_descriptive", "N/A"),
        "base_strategy_type": strategy_data["params"].get(
            "strategy_type_for_logic", "N/A"
        ),
        "parameters": serializable_params,
        "performance_metrics": serializable_metrics,
    }


# --- UI Update Function ---
# ... (update_streamlit_ui_dynamic remains largely the same, ensure it handles metrics_display_ui.get gracefully) ...
def update_streamlit_ui_dynamic():
    # Iteration count refers to batches now
    status_placeholder.info(
        f"Batch {st.session_state.current_batch_num}/{max_discovery_iterations_config}. "
        f"Total strategies processed: {st.session_state.total_strategies_processed}. "
        f"Found: {len(st.session_state.discovered_strategies)} diverse strategies."
    )
    if max_discovery_iterations_config > 0:
        progress_bar_placeholder.progress(
            st.session_state.current_batch_num / max_discovery_iterations_config
        )

    # ... (The rest of the plotting and results display logic is mostly unchanged)
    # Ensure that any access to metrics like 'average_investment_usd' uses .get() for safety
    # as it was added later.
    with st.container():
        if st.session_state.discovered_strategies:
            fig_individual, ax_individual = plt.subplots(figsize=(16, 7))
            for strat_data_ui in st.session_state.discovered_strategies:
                if "trades_df" not in strat_data_ui or strat_data_ui["trades_df"].empty:
                    continue
                trades_df_plot_ui = (
                    strat_data_ui["trades_df"]
                    .sort_values(by="sell_time")
                    .reset_index(drop=True)
                )
                if trades_df_plot_ui.empty:
                    continue
                trades_df_plot_ui["cumulative_pnl_usd"] = trades_df_plot_ui[
                    "pnl_usd"
                ].cumsum()
                pnl_ui, trades_ui = trades_df_plot_ui["pnl_usd"].sum(), len(
                    trades_df_plot_ui
                )
                wr_ui = (
                    (trades_df_plot_ui["pnl_usd"] > 0).sum() / trades_ui * 100
                    if trades_ui > 0
                    else 0.0
                )
                label_ui = f"{strat_data_ui.get('name_descriptive','N/A')} (PNL:${pnl_ui:,.0f},Tr:{trades_ui},WR:{wr_ui:.0f}%)"
                if len(label_ui) > 80:
                    base_type = strat_data_ui["params"].get(
                        "strategy_type_for_logic", "N/A"
                    )[:5]
                    label_ui = f"{base_type}.. (PNL:${pnl_ui:,.0f},Tr:{trades_ui},WR:{wr_ui:.0f}%)"
                ax_individual.plot(
                    trades_df_plot_ui.index,
                    trades_df_plot_ui["cumulative_pnl_usd"],
                    label=label_ui,
                    marker=".",
                    markersize=2,
                    linewidth=0.8,
                    alpha=0.8,
                )
            ax_individual.set_title(
                "Individual Discovered Strategies (PNL vs Trade Number)", fontsize=14
            )
            ax_individual.set_xlabel("Trade Number", fontsize=10)
            ax_individual.set_ylabel("Cumulative PNL (USD)", fontsize=10)
            ax_individual.legend(fontsize=7, loc="upper left")
            ax_individual.grid(True, linestyle="--", alpha=0.6)
            plt.tight_layout()
            plot_individual_placeholder.pyplot(fig_individual)
            plt.close(fig_individual)
        else:
            plot_individual_placeholder.empty()

        if not st.session_state.combined_portfolio_df.empty:
            fig_portfolio, ax_portfolio = plt.subplots(figsize=(16, 7))
            portfolio_df_ui = st.session_state.combined_portfolio_df.copy()
            portfolio_df_ui["sell_time_dt"] = pd.to_datetime(
                portfolio_df_ui["sell_time"], errors="coerce", utc=True
            )
            portfolio_df_ui = portfolio_df_ui.dropna(
                subset=["sell_time_dt"]
            ).sort_values(by="sell_time_dt")
            if not portfolio_df_ui.empty:
                portfolio_df_ui["cumulative_pnl_usd"] = portfolio_df_ui[
                    "pnl_usd"
                ].cumsum()
                total_portfolio_pnl_ui = portfolio_df_ui["pnl_usd"].sum()
                ax_portfolio.plot(
                    portfolio_df_ui["sell_time_dt"],
                    portfolio_df_ui["cumulative_pnl_usd"],
                    label=f"COMBINED PORTFOLIO (PNL: ${total_portfolio_pnl_ui:,.0f}, Trades: {len(portfolio_df_ui)})",
                    color="black",
                    linewidth=1.5,
                    linestyle="-",
                )
                ax_portfolio.xaxis.set_major_formatter(
                    mdates.DateFormatter("%y-%m-%d %H:%M")
                )
                plt.setp(ax_portfolio.get_xticklabels(), rotation=30, ha="right")
            else:
                ax_portfolio.text(
                    0.5,
                    0.5,
                    "No valid time data for portfolio.",
                    ha="center",
                    va="center",
                    transform=ax_portfolio.transAxes,
                )
            ax_portfolio.set_title(
                "Combined Portfolio Performance (PNL vs Time)", fontsize=14
            )
            ax_portfolio.set_xlabel("Time (Trade Sell Time)", fontsize=10)
            ax_portfolio.set_ylabel("Cumulative PNL (USD)", fontsize=10)
            if not portfolio_df_ui.empty:
                ax_portfolio.legend(fontsize=9)
            ax_portfolio.grid(True, linestyle="--", alpha=0.6)
            plt.tight_layout()
            plot_portfolio_placeholder.pyplot(fig_portfolio)
            plt.close(fig_portfolio)
        else:
            plot_portfolio_placeholder.empty()

    with results_summary_placeholder:
        if st.session_state.discovered_strategies:
            st.subheader("Discovered Strategies Summary")
            for idx_ui, strat_data_ui in enumerate(
                st.session_state.discovered_strategies
            ):
                st.markdown(
                    f"**Strategy {idx_ui+1}: {strat_data_ui.get('name_descriptive', 'N/A')}**"
                )
                col1_ui, col2_ui = st.columns(2)
                with col1_ui:
                    st.write(
                        f"Base Type: `{strat_data_ui['params'].get('strategy_type_for_logic', 'N/A')}`"
                    )
                    relevant_params_for_type = STRATEGY_PARAMETER_SPACES.get(
                        strat_data_ui["params"].get(
                            "strategy_type_for_logic", "PF_DipBuy"
                        ),
                        {},
                    )
                    display_specific_params = {
                        k: strat_data_ui["params"].get(k)
                        for k in relevant_params_for_type
                        if k in strat_data_ui["params"]
                    }
                    st.write("Core Logic Params:")
                    st.json(display_specific_params, expanded=False)
                with col2_ui:
                    general_params_display = {
                        "Hold Duration (s)": strat_data_ui["params"].get(
                            "SECONDS_TO_HOLD_BEFORE_SELL"
                        ),
                        "Take Profit (%)": f"{strat_data_ui['params'].get('TAKE_PROFIT_PERCENTAGE',0)*100:.2f}%",
                        "Stop Loss (%)": f"{strat_data_ui['params'].get('STOP_LOSS_PERCENTAGE',0)*100:.2f}%",
                        "Trailing SL (%)": (
                            f"{strat_data_ui['params'].get('TRAILING_STOP_LOSS_PCT',0)*100:.2f}%"
                            if strat_data_ui["params"].get("TRAILING_STOP_LOSS_PCT")
                            is not None
                            else "None"
                        ),
                        "Rebalance Enabled": strat_data_ui["params"].get(
                            "REBALANCE_ENABLED", False
                        ),
                    }
                    if general_params_display["Rebalance Enabled"]:
                        general_params_display["REBALANCE_START_BUY_USD"] = (
                            strat_data_ui["params"].get("REBALANCE_START_BUY_USD")
                        )
                        general_params_display["REBALANCE_CAP_BUY_USD"] = strat_data_ui[
                            "params"
                        ].get("REBALANCE_CAP_BUY_USD")
                        general_params_display["REBALANCE_WIN_INCREASE_PCT"] = (
                            f"{strat_data_ui['params'].get('REBALANCE_WIN_INCREASE_PCT',0)*100:.0f}%"
                        )
                        general_params_display["REBALANCE_LOSS_DECREASE_PCT"] = (
                            f"{strat_data_ui['params'].get('REBALANCE_LOSS_DECREASE_PCT',0)*100:.0f}%"
                        )
                    else:
                        general_params_display["SIMULATED_INVESTMENT_PER_TRADE_USD"] = (
                            strat_data_ui["params"].get(
                                "SIMULATED_INVESTMENT_PER_TRADE_USD"
                            )
                        )
                    st.write("General Trade Params:")
                    st.json(general_params_display, expanded=False)
                st.write("Performance Metrics:")
                metrics_display_ui = {
                    k: (float(v) if isinstance(v, (np.float64, np.int64)) else v)
                    for k, v in strat_data_ui.get("metrics", {}).items()
                }
                metrics_display_formatted = {}
                for k, v_met in metrics_display_ui.items():
                    if k == "win_rate":
                        metrics_display_formatted[k] = f"{v_met:.2f}%"
                    elif k == "rr_ratio":
                        metrics_display_formatted[k] = (
                            f"{v_met:.2f}:1" if v_met != float("inf") else "inf:1"
                        )
                    elif k in [
                        "total_pnl_usd",
                        "max_drawdown_usd",
                        "avg_profit_per_trade",
                        "average_investment_usd",
                        "final_investment_usd",
                    ]:
                        metrics_display_formatted[k] = f"${v_met:,.2f}"
                    elif k == "avg_hold_duration_seconds":
                        metrics_display_formatted[k] = (
                            f"{v_met:.0f}s" if v_met is not None else "N/A"
                        )
                    else:
                        metrics_display_formatted[k] = v_met
                st.json(metrics_display_formatted, expanded=False)
                if (
                    "trades_df" in strat_data_ui
                    and not strat_data_ui["trades_df"].empty
                ):
                    st.write("Sample Trades (first 3):")
                    st.dataframe(strat_data_ui["trades_df"].head(3))
                else:
                    st.write("No trades executed for this strategy.")
                st.markdown("---")
        else:
            st.write("No strategies discovered that meet primary criteria.")

    with portfolio_summary_placeholder:
        if not st.session_state.combined_portfolio_df.empty:
            st.subheader("Combined Portfolio Summary")
            portfolio_metrics_ui = calculate_strategy_metrics(
                st.session_state.combined_portfolio_df
            )
            portfolio_metrics_display = {
                k: (float(v) if isinstance(v, (np.float64, np.int64)) else v)
                for k, v in portfolio_metrics_ui.items()
            }
            portfolio_metrics_formatted = {}
            for k, v_port_met in portfolio_metrics_display.items():
                if k == "win_rate":
                    portfolio_metrics_formatted[k] = f"{v_port_met:.2f}%"
                elif k == "rr_ratio":
                    portfolio_metrics_formatted[k] = (
                        f"{v_port_met:.2f}:1" if v_port_met != float("inf") else "inf:1"
                    )
                elif k in [
                    "total_pnl_usd",
                    "max_drawdown_usd",
                    "avg_profit_per_trade",
                    "average_investment_usd",
                    "final_investment_usd",
                ]:
                    portfolio_metrics_formatted[k] = f"${v_port_met:,.2f}"
                elif k == "avg_hold_duration_seconds":
                    portfolio_metrics_formatted[k] = (
                        f"{v_port_met:.0f}s" if v_port_met is not None else "N/A"
                    )
                else:
                    portfolio_metrics_formatted[k] = v_port_met
            st.json(portfolio_metrics_formatted)
        else:
            st.write("No portfolio data (no discovered strategies had trades).")

    with log_placeholder:
        st.subheader("Discovery Log")
        for msg_ui in reversed(
            st.session_state.log_messages[-30:]
        ):  # Show last 30 messages
            st.text(msg_ui)


# --- Main App Logic (Discovery) ---
if "discovery_started" not in st.session_state:
    st.session_state.discovery_started = False
if "discovery_complete" not in st.session_state:
    st.session_state.discovery_complete = False
if "current_batch_num" not in st.session_state:
    st.session_state.current_batch_num = 0  # Tracks batches
if "total_strategies_processed" not in st.session_state:
    st.session_state.total_strategies_processed = 0  # Total individual strategies
if "discovered_strategies" not in st.session_state:
    st.session_state.discovered_strategies = []
if "all_price_data_df" not in st.session_state:
    st.session_state.all_price_data_df = pd.DataFrame()
if "log_messages" not in st.session_state:
    st.session_state.log_messages = []
if "found_high_pnl_target_strategy" not in st.session_state:
    st.session_state.found_high_pnl_target_strategy = False
if "combined_portfolio_df" not in st.session_state:
    st.session_state.combined_portfolio_df = pd.DataFrame()
if "cached_first_timestamps" not in st.session_state:
    st.session_state.cached_first_timestamps = None
if "data_source_id_for_timestamps" not in st.session_state:
    st.session_state.data_source_id_for_timestamps = None
if "data_path_last_loaded" not in st.session_state:
    st.session_state.data_path_last_loaded = ""
if "last_sidebar_config_hash" not in st.session_state:
    st.session_state.last_sidebar_config_hash = None
if "selected_strategy_types_at_start" not in st.session_state:
    st.session_state.selected_strategy_types_at_start = []
if "data_path_used_for_cache" not in st.session_state:
    st.session_state.data_path_used_for_cache = None


st.title("🚀 Strategy Discovery Engine (Parallel Processing)")
status_placeholder = st.empty()
progress_bar_placeholder = st.empty()
plot_individual_placeholder = st.empty()
plot_portfolio_placeholder = st.empty()
results_summary_placeholder = st.expander(
    "Discovered Strategies Summary", expanded=True
)
portfolio_summary_placeholder = st.expander(
    "Combined Portfolio Summary", expanded=False
)
log_placeholder = st.expander("Discovery Log", expanded=False)

current_sidebar_config_tuple = (
    number_of_strategies_to_discover_config,
    max_discovery_iterations_config,
    min_trades_config,
    min_pnl_config,
    target_pnl_config,
    max_losses_config,
    data_path_config,
    data_window_min_config,
    tuple(sorted(selected_strategy_types_config)),
)
current_config_hash_for_run = hash(current_sidebar_config_tuple)

if st.sidebar.button("🚀 Start Discovery", key="main_discovery_button_v8_par"):
    if not selected_strategy_types_config:
        st.sidebar.error("Please select at least one strategy type to discover.")
        st.session_state.discovery_started = False
        st.session_state.discovery_complete = False
        st.session_state.current_batch_num = 0
        st.session_state.total_strategies_processed = 0
        st.session_state.log_messages.append(
            "Discovery attempt failed: No strategy types selected."
        )
    else:
        st.session_state.discovery_started = True
        st.session_state.discovery_complete = False
        st.session_state.current_batch_num = 0
        st.session_state.total_strategies_processed = 0
        st.session_state.discovered_strategies = []
        st.session_state.log_messages = [
            f"Discovery process initializing at {datetime.now(timezone.utc).isoformat()}..."
        ]
        st.session_state.found_high_pnl_target_strategy = False
        st.session_state.combined_portfolio_df = pd.DataFrame()
        st.session_state.cached_first_timestamps = None
        st.session_state.data_source_id_for_timestamps = None
        st.session_state.data_path_used_for_cache = None
        st.session_state.last_sidebar_config_hash = current_config_hash_for_run
        st.session_state.selected_strategy_types_at_start = (
            selected_strategy_types_config
        )

        if (
            st.session_state.all_price_data_df.empty
            or st.session_state.get("data_path_last_loaded") != data_path_config
        ):
            st.session_state.log_messages.append(
                f"Loading data from {data_path_config}..."
            )
            with st.spinner("Loading historical data..."):
                st.session_state.all_price_data_df = load_local_data(data_path_config)
            st.session_state.data_path_last_loaded = data_path_config

        if st.session_state.all_price_data_df.empty:
            st.error("Historical data loading failed. Discovery cannot start.")
            st.session_state.discovery_started = False
            st.session_state.discovery_complete = True
            st.session_state.log_messages.append(
                "Historical data loading failed. Discovery stopped."
            )
        else:
            st.success(
                f"Historical data loaded. Starting discovery batches (up to {WORKER_PROCESSES} strategies/batch)..."
            )
            st.session_state.log_messages.append(
                "Historical data loaded. Starting discovery iterations..."
            )
            # Pre-calculate first_timestamps_series here
            current_data_id = id(st.session_state.all_price_data_df)
            if (
                st.session_state.get("cached_first_timestamps") is None
                or st.session_state.get("data_source_id_for_timestamps")
                != current_data_id
                or st.session_state.get("data_path_used_for_cache")
                != st.session_state.data_path_last_loaded
            ):  # check against loaded path
                if (
                    not st.session_state.all_price_data_df.empty
                    and "token_mint" in st.session_state.all_price_data_df.columns
                ):
                    st.session_state.cached_first_timestamps = (
                        st.session_state.all_price_data_df.groupby(
                            "token_mint", group_keys=False
                        )
                        .apply(
                            lambda x: x.index.min(), include_groups=False
                        )  # ensure include_groups=False
                        .sort_values(ascending=False)
                    )
                    st.session_state.data_source_id_for_timestamps = current_data_id
                    st.session_state.data_path_used_for_cache = (
                        st.session_state.data_path_last_loaded
                    )
                else:  # Should not happen if data loaded successfully
                    st.session_state.cached_first_timestamps = pd.Series(
                        dtype="datetime64[ns, UTC]"
                    )
                    st.session_state.log_messages.append(
                        "Warning: Could not compute token first timestamps."
                    )
        st.rerun()


if st.session_state.discovery_started and not st.session_state.discovery_complete:
    if st.session_state.get("last_sidebar_config_hash") != current_config_hash_for_run:
        st.warning("Discovery parameters changed. Stopping current run.")
        st.session_state.discovery_started = False
        st.session_state.discovery_complete = True
        st.session_state.log_messages.append(
            "Discovery parameters changed. Run stopped."
        )
        st.rerun()

    elif (
        st.session_state.current_batch_num < max_discovery_iterations_config
    ):  # Loop for batches
        if (
            st.session_state.all_price_data_df.empty
            or st.session_state.cached_first_timestamps is None
            or st.session_state.cached_first_timestamps.empty
        ):
            st.error("Data or token timestamps unavailable. Stopping discovery.")
            st.session_state.discovery_started = False
            st.session_state.discovery_complete = True
            st.session_state.log_messages.append(
                "Data/timestamps error. Discovery stopped."
            )
            update_streamlit_ui_dynamic()
            st.rerun()

        selected_types_for_this_run = st.session_state.selected_strategy_types_at_start
        if not selected_types_for_this_run:
            st.error("Internal error: No strategy types for run. Stopping discovery.")
            st.session_state.discovery_started = False
            st.session_state.discovery_complete = True
            st.session_state.log_messages.append(
                f"Batch {st.session_state.current_batch_num + 1}: Stopping - no strategy types."
            )
            update_streamlit_ui_dynamic()
            st.rerun()

        tasks_for_pool = []
        # WORKER_PROCESSES strategies per batch
        for i_in_batch in range(WORKER_PROCESSES):
            # Calculate the true global iteration number for this strategy
            current_global_iteration = (
                st.session_state.total_strategies_processed + i_in_batch
            )

            try:
                selected_strategy_type = random.choice(selected_types_for_this_run)
            except IndexError:  # Should be caught by above check but as a safeguard
                st.session_state.log_messages.append(
                    f"Strategy gen failed: Empty type list for strat {current_global_iteration + 1}."
                )
                continue

            specific_type_param_space = STRATEGY_PARAMETER_SPACES[
                selected_strategy_type
            ]
            randomly_generated_base_params = generate_random_params(
                BASE_PARAMS_TEMPLATE_RANGES
            )
            randomly_generated_specific_params = generate_random_params(
                specific_type_param_space
            )
            current_run_params_main = {
                **get_default_feature_params(),
                **FIXED_BASE_PARAMS,
                **randomly_generated_base_params,
                **randomly_generated_specific_params,
                "strategy_type_for_logic": selected_strategy_type,
            }
            # TP/SL logic from original
            tp_pct = current_run_params_main.get("TAKE_PROFIT_PERCENTAGE")
            sl_pct = current_run_params_main.get("STOP_LOSS_PERCENTAGE")
            if tp_pct is None or not isinstance(tp_pct, (int, float)):
                tp_pct = 0.50
                current_run_params_main["TAKE_PROFIT_PERCENTAGE"] = tp_pct
            if sl_pct is None or not isinstance(sl_pct, (int, float)):
                sl_pct = 0.10
                current_run_params_main["STOP_LOSS_PERCENTAGE"] = sl_pct
            tp_pct = float(tp_pct)
            sl_pct = float(sl_pct)
            if sl_pct <= 0:
                current_run_params_main["STOP_LOSS_PERCENTAGE"] = 0.01
            elif tp_pct > 0.01 and sl_pct >= tp_pct:
                corrected_sl = round(tp_pct * random.uniform(0.3, 0.8), 4)
                current_run_params_main["STOP_LOSS_PERCENTAGE"] = max(
                    corrected_sl, 0.01
                )
            elif tp_pct <= 0.01 and sl_pct >= tp_pct:
                current_run_params_main["STOP_LOSS_PERCENTAGE"] = 0.01

            strategy_name_candidate_main = (
                f"DSCV_{selected_strategy_type}_Iter{current_global_iteration + 1}"
            )
            temp_strat_config_main = {
                "name": strategy_name_candidate_main,
                "params": current_run_params_main,
            }

            tasks_for_pool.append(
                (
                    st.session_state.all_price_data_df,
                    temp_strat_config_main,
                    data_window_min_config,
                    st.session_state.cached_first_timestamps,
                    strategy_name_candidate_main,
                    selected_strategy_type,
                    current_global_iteration,  # Pass the global iteration number
                )
            )

        batch_results = []
        if tasks_for_pool:
            try:
                with multiprocessing.Pool(processes=WORKER_PROCESSES) as pool:
                    batch_results = pool.map(run_backtest_worker, tasks_for_pool)
            except Exception as e_pool:
                st.error(f"Multiprocessing Pool Error: {e_pool}")
                st.session_state.log_messages.append(
                    f"CRITICAL Pool Error: {e_pool}. Stopping."
                )
                st.session_state.discovery_started = False
                st.session_state.discovery_complete = True
                update_streamlit_ui_dynamic()
                st.rerun()

        # Process batch_results
        for result_item in batch_results:
            if (
                result_item is None
            ):  # Should ideally not happen if worker returns error tuple
                st.session_state.log_messages.append(
                    f"Worker returned None for a strategy in batch {st.session_state.current_batch_num + 1}."
                )
                continue  # Skip this result

            (
                executed_trades_list,
                metrics_candidate_main,
                log_msg_from_worker,
                temp_strat_config_returned,
                current_run_params_returned,
                selected_strategy_type_returned,
                iter_num_returned,
            ) = result_item

            st.session_state.log_messages.append(log_msg_from_worker)

            if (
                executed_trades_list is not None and metrics_candidate_main is not None
            ):  # Successful worker execution
                trades_df_candidate_main = pd.DataFrame(
                    executed_trades_list
                )  # Can be empty if no trades

                if (
                    not trades_df_candidate_main.empty
                    and metrics_candidate_main["trades_count"] >= min_trades_config
                    and metrics_candidate_main["total_pnl_usd"] >= min_pnl_config
                    and metrics_candidate_main["max_consecutive_losses"]
                    <= max_losses_config
                ):

                    pnl_met_main = metrics_candidate_main.get("total_pnl_usd", 0)
                    desc_name_main = (
                        f"{selected_strategy_type_returned[:5]}_"
                        f"Hold{current_run_params_returned.get('SECONDS_TO_HOLD_BEFORE_SELL',0)//60}m_"
                        f"TP{current_run_params_returned.get('TAKE_PROFIT_PERCENTAGE',0)*100:.0f}%_"
                        f"SL{current_run_params_returned.get('STOP_LOSS_PERCENTAGE',0)*100:.0f}%_"
                    )
                    if current_run_params_returned.get("REBALANCE_ENABLED", False):
                        desc_name_main += f"Rebal_PNL${pnl_met_main:,.0f}"
                    else:
                        desc_name_main += f"Inv${current_run_params_returned.get('SIMULATED_INVESTMENT_PER_TRADE_USD', 100):.0f}_PNL${pnl_met_main:,.0f}"

                    candidate_data_main = {
                        "name": temp_strat_config_returned["name"],  # Use returned name
                        "name_descriptive": desc_name_main,
                        "params": current_run_params_returned,
                        "metrics": metrics_candidate_main,
                        "trades_df": trades_df_candidate_main,
                    }

                    div_thresh_main = {  # Keep these thresholds
                        "TAKE_PROFIT_PERCENTAGE": 0.10,
                        "STOP_LOSS_PERCENTAGE": 0.02,
                        "SECONDS_TO_HOLD_BEFORE_SELL": 120,
                        "REBALANCE_ENABLED": 0,
                        "SIMULATED_INVESTMENT_PER_TRADE_USD": 10,
                        "DIP_PERCENTAGE_FROM_PEAK_TO_BUY": STRATEGY_PARAMETER_SPACES.get(
                            "PF_DipBuy", {}
                        )
                        .get("DIP_PERCENTAGE_FROM_PEAK_TO_BUY", {})
                        .get("step", 0.05)
                        * 2,
                        "MIN_RECOVERY_AFTER_DIP_PCT": STRATEGY_PARAMETER_SPACES.get(
                            "PF_DipBuy", {}
                        )
                        .get("MIN_RECOVERY_AFTER_DIP_PCT", {})
                        .get("step", 0.01)
                        * 2,
                        "PERCENT_DOWN_TO_BUY_FROM_RECENT_HIGH": STRATEGY_PARAMETER_SPACES.get(
                            "PercentDownBuy", {}
                        )
                        .get("PERCENT_DOWN_TO_BUY_FROM_RECENT_HIGH", {})
                        .get("step", 0.05)
                        * 2,
                        "LOOKBACK_FOR_RECENT_HIGH_SECONDS": STRATEGY_PARAMETER_SPACES.get(
                            "PercentDownBuy", {}
                        )
                        .get("LOOKBACK_FOR_RECENT_HIGH_SECONDS", {})
                        .get("step", 30)
                        * 2,
                        "MIN_RECOVERY_AFTER_PERCENT_DOWN_PCT": STRATEGY_PARAMETER_SPACES.get(
                            "PercentDownBuy", {}
                        )
                        .get("MIN_RECOVERY_AFTER_PERCENT_DOWN_PCT", {})
                        .get("step", 0.01)
                        * 2,
                        "min_price_velocity_30s_pct": 0.001,
                        "min_dexs_txns_m5_buys": 3,
                        "TRAILING_STOP_LOSS_PCT": 0.01,
                        "LOOKBACK_FOR_SWING_HIGH_LOW_SECONDS": STRATEGY_PARAMETER_SPACES.get(
                            "FibonacciProxy", {}
                        )
                        .get("LOOKBACK_FOR_SWING_HIGH_LOW_SECONDS", {})
                        .get("step", 60)
                        * 2,
                        "FIB_ENTRY_LEVEL_PCT_DOWN_FROM_HIGH": 0.05,
                        "MIN_RECOVERY_AFTER_FIB_PCT": STRATEGY_PARAMETER_SPACES.get(
                            "FibonacciProxy", {}
                        )
                        .get("MIN_RECOVERY_AFTER_FIB_PCT", {})
                        .get("step", 0.005)
                        * 2,
                        "min_ta_rsi_14_1m": 5,
                    }
                    is_diverse_main = check_diversity_multistrat(
                        current_run_params_returned,
                        st.session_state.discovered_strategies,
                        div_thresh_main,
                    )
                    is_high_pnl_main = (
                        metrics_candidate_main["total_pnl_usd"] >= target_pnl_config
                    )

                    added_or_replaced_main = False
                    if (
                        len(st.session_state.discovered_strategies)
                        < number_of_strategies_to_discover_config
                    ):
                        if is_diverse_main or (
                            is_high_pnl_main
                            and not st.session_state.found_high_pnl_target_strategy
                        ):
                            st.session_state.discovered_strategies.append(
                                candidate_data_main
                            )
                            added_or_replaced_main = True
                            if is_high_pnl_main:
                                st.session_state.found_high_pnl_target_strategy = True
                            # Log for this specific strategy is already in log_msg_from_worker
                    else:  # Try to replace if better
                        st.session_state.discovered_strategies.sort(
                            key=lambda s: s["metrics"]["total_pnl_usd"], reverse=True
                        )
                        worst_in_discovered_main = (
                            st.session_state.discovered_strategies[-1]
                        )
                        replace_cond_main = False
                        if (
                            metrics_candidate_main["total_pnl_usd"]
                            > worst_in_discovered_main["metrics"]["total_pnl_usd"]
                        ):
                            replace_cond_main = True
                            # Additional diversity check when replacing (optional, complex to maintain)
                        if (
                            is_high_pnl_main
                            and metrics_candidate_main["total_pnl_usd"]
                            > worst_in_discovered_main["metrics"]["total_pnl_usd"]
                        ):
                            replace_cond_main = True  # Prioritize high PNL target

                        if (
                            replace_cond_main and is_diverse_main
                        ):  # Ensure replacement is also diverse from the rest
                            st.session_state.discovered_strategies.pop()
                            st.session_state.discovered_strategies.append(
                                candidate_data_main
                            )
                            added_or_replaced_main = True
                            if is_high_pnl_main:
                                st.session_state.found_high_pnl_target_strategy = True

                    if added_or_replaced_main:
                        st.session_state.discovered_strategies.sort(
                            key=lambda s: s["metrics"]["total_pnl_usd"], reverse=True
                        )
                        all_trades_dfs_main = [
                            s["trades_df"]
                            for s in st.session_state.discovered_strategies
                            if "trades_df" in s and not s["trades_df"].empty
                        ]
                        if all_trades_dfs_main:
                            st.session_state.combined_portfolio_df = (
                                pd.concat(all_trades_dfs_main, ignore_index=True)
                                .sort_values(by="sell_time")
                                .reset_index(drop=True)
                            )
                        else:
                            st.session_state.combined_portfolio_df = pd.DataFrame()
            # else: Worker failed or no valid trades/metrics (already logged by worker log message)

        st.session_state.total_strategies_processed += len(
            tasks_for_pool
        )  # Increment by number of tasks attempted
        st.session_state.current_batch_num += 1
        update_streamlit_ui_dynamic()
        time.sleep(0.01)  # Small delay for UI
        st.rerun()

    else:  # Max batches reached
        st.session_state.discovery_started = False
        st.session_state.discovery_complete = True
        st.session_state.log_messages.append(
            f"Max batches ({max_discovery_iterations_config}) reached. Discovery finished."
        )
        # No st.rerun() here, fall through to final display

# --- Final Display / Initial State ---
if not st.session_state.discovery_started:
    update_streamlit_ui_dynamic()
    if st.session_state.discovery_complete:
        if st.session_state.current_batch_num >= max_discovery_iterations_config:
            status_placeholder.success("🎉 Multi-Strategy Discovery Finished! 🎉")
            st.balloons()
        elif (
            st.session_state.all_price_data_df.empty
            and st.session_state.data_path_last_loaded
        ):
            status_placeholder.error("Discovery failed: Could not load data.")
        else:
            status_placeholder.warning("Discovery stopped.")
        progress_bar_placeholder.empty()

        if st.session_state.discovered_strategies:
            st.sidebar.markdown("---")
            st.sidebar.subheader("Export Results")
            strategies_to_export = [
                prepare_strategy_for_json(s)
                for s in st.session_state.discovered_strategies
            ]
            try:
                json_string = json.dumps(strategies_to_export, indent=4, default=str)
                st.sidebar.download_button(
                    label="📥 Download Discovered Strategies (JSON)",
                    data=json_string,
                    file_name=f"discovered_strategies_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    key="download_json_button_final_v8_par",
                )
            except Exception as e_json:
                st.sidebar.error(f"Error preparing JSON: {e_json}")
            if not st.session_state.combined_portfolio_df.empty:
                try:
                    portfolio_to_export_df = (
                        st.session_state.combined_portfolio_df.copy()
                    )
                    dt_cols = ["buy_time", "sell_time", "graduated_at"]
                    for col in dt_cols:
                        if col in portfolio_to_export_df.columns:
                            portfolio_to_export_df[col] = pd.to_datetime(
                                portfolio_to_export_df[col], errors="coerce", utc=True
                            )
                            if hasattr(portfolio_to_export_df[col], "dt"):
                                portfolio_to_export_df[col] = (
                                    portfolio_to_export_df[col]
                                    .dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
                                    .fillna("")
                                )
                            else:
                                portfolio_to_export_df[col] = (
                                    portfolio_to_export_df[col]
                                    .astype(str)
                                    .replace("NaT", "")
                                )
                    csv_portfolio = portfolio_to_export_df.to_csv(index=False).encode(
                        "utf-8"
                    )
                    st.sidebar.download_button(
                        label="📥 Download Portfolio Trades (CSV)",
                        data=csv_portfolio,
                        file_name=f"combined_portfolio_trades_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        key="download_portfolio_csv_button_final_v8_par",
                    )
                except Exception as e_csv:
                    st.sidebar.error(f"Error creating portfolio CSV: {e_csv}")
        elif st.session_state.current_batch_num >= max_discovery_iterations_config:
            results_summary_placeholder.warning(
                "Discovery complete. No strategies met all criteria."
            )
    elif st.session_state.current_batch_num == 0:
        status_placeholder.info(
            "Configure discovery parameters and click 'Start Discovery'."
        )
