import asyncio
import atexit
import json
import os
import time
import traceback
from datetime import datetime, timedelta, timezone

import aiohttp  # Added for DexScreener
import joblib  # For loading ML models, scalers
import numpy as np
import pandas as pd
import xgboost as xgb  # Not strictly needed if joblib loads model correctly

# --- Configuration ---
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 12345
SNIPER_HOST = "127.0.0.1"
SNIPER_PORT = 54321
SNIPER_CONNECTION_RETRY_DELAY = 5

# IMPORTANT: UPDATE THIS PATH
STRATEGIES_FILE_PATH = "/Users/tryt0n/Documents/ML-bot/APP/strategiesfile.json"
SIMULATION_STATE_FILE = "simulationstate_instructor_v2.json"
SENT_INSTRUCTIONS_LOG_FILE = "sent_instructions_log_v2.csv"
TOKEN_PRICE_HISTORY_MAX_AGE_MINUTES = 60
MAX_HISTORY_POINTS_PER_TOKEN = 500
DEBUG_MODE = True

# New Filter Configurations
MIN_MARKET_CAP_FILTER = 33000  # USD
MAX_MARKET_CAP_FILTER = 700000  # USD Example: Max 1 Million USD market cap, set to None or float('inf') to disable
MIN_VOLUME_5M_FILTER = 4000  # USD in the last 5 minutes

# DexScreener Configuration
DEXSCREENER_CHAIN_ID_DEFAULT = (
    "solana"  # Default chain_id if not provided in token data
)
DEXSCREENER_API_ENDPOINT_TEMPLATE = (
    "https://api.dexscreener.com/orders/v1/{chainId}/{tokenAddress}"
)
DEXSCREENER_FETCH_INTERVAL_SECONDS = 3
DEXSCREENER_FETCH_TIMEOUT_MINUTES = 5


# --- Global State ---
loaded_strategies_configs = []
strategy_params_map = {}
active_signals_sent = {}
strategy_signal_counts = {}
sent_instructions_log_df = pd.DataFrame()
token_price_history = {}
active_listener_internal_tokens = {}
last_debug_print_times = {}
last_state_save_print_time = 0
sniper_writer = None
sniper_reader = None

loaded_ml_components = {}

# New Global State for DexScreener
token_dexscreener_status = (
    {}
)  # {token_mint: {'status': 'pending'/'approved'/'failed_timeout', 'last_checked': datetime, 'fetch_task': asyncio.Task, 'start_time': datetime, 'chain_id': str}}


# --- Helper: Datetime Parsing ---
def parse_datetime_from_string(dt_str):
    if pd.isna(dt_str):
        return None
    if isinstance(dt_str, (datetime, pd.Timestamp)):
        dt_obj = dt_str.to_pydatetime() if isinstance(dt_str, pd.Timestamp) else dt_str
        return (
            dt_obj.replace(tzinfo=timezone.utc)
            if dt_obj.tzinfo is None
            else dt_obj.astimezone(timezone.utc)
        )
    dt_str = str(dt_str)
    if dt_str.endswith("Z"):
        dt_str = dt_str[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(dt_str)
    except ValueError:
        try:
            dt = datetime.strptime(dt_str, "%Y-%m-%dT%H:%M:%S.%f%z")
        except ValueError:
            try:
                dt = datetime.strptime(dt_str, "%Y-%m-%dT%H:%M:%S%z")
            except ValueError:
                try:
                    dt = datetime.strptime(dt_str, "%Y-%m-%dT%H:%M:%S.%f")
                    dt = dt.replace(tzinfo=timezone.utc)
                except ValueError:
                    try:
                        dt = datetime.strptime(dt_str, "%Y-%m-%dT%H:%M:%S")
                        dt = dt.replace(tzinfo=timezone.utc)
                    except ValueError:
                        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


# --- Helper: Load Strategies ---
def load_strategies():
    global loaded_strategies_configs, strategy_params_map, strategy_signal_counts, loaded_ml_components
    if not os.path.exists(STRATEGIES_FILE_PATH):
        print(f"[CRITICAL] Strategies file not found: {STRATEGIES_FILE_PATH}.")
        return False
    try:
        with open(STRATEGIES_FILE_PATH, "r") as f:
            loaded_strategies_configs_raw = json.load(f)

        loaded_strategies_configs = []
        strategy_params_map = {}
        loaded_ml_components = {}  # Reset

        for strategy_config_item in loaded_strategies_configs_raw:
            if (
                not isinstance(strategy_config_item, dict)
                or "parameters" not in strategy_config_item
            ):
                print(
                    f"[WARNING] Invalid strategy format: {str(strategy_config_item)[:100]}. Skipping."
                )
                continue

            params = strategy_config_item["parameters"]
            name_unique = strategy_config_item.get(
                "name_descriptive",
                f"Unnamed_{len(strategy_params_map)}_{strategy_config_item.get('base_strategy_type', 'UNK')}",
            )
            base_type = strategy_config_item.get("base_strategy_type", "Unknown")

            if base_type.startswith("ML_"):  # ML Strategy
                model_p = params.get("model_path")
                scaler_p = params.get("scaler_path")
                features = params.get("features_used")
                threshold = params.get("prediction_threshold")
                imputation_note = params.get(
                    "imputation_method_note", "Unknown imputation method"
                )

                if not (
                    model_p
                    and os.path.exists(model_p)
                    and features
                    and threshold is not None
                ):
                    print(
                        f"[ERROR] ML Strategy '{name_unique}' missing critical components (model_path, features_used, threshold) or model file not found. Skipping."
                    )
                    continue
                try:
                    model_obj = joblib.load(model_p)
                    scaler_obj = (
                        joblib.load(scaler_p)
                        if scaler_p and os.path.exists(scaler_p)
                        else None
                    )
                    loaded_ml_components[name_unique] = {
                        "model": model_obj,
                        "scaler": scaler_obj,
                        "features_used": features,
                        "prediction_threshold": float(threshold),
                        "imputation_note": imputation_note,
                    }
                    if DEBUG_MODE:
                        print(
                            f"[LISTENER] Loaded ML components for strategy: {name_unique} (Imputation: {imputation_note})"
                        )
                except Exception as e:
                    print(
                        f"[ERROR] Failed to load ML artifacts for '{name_unique}': {e}. Skipping."
                    )
                    traceback.print_exc()
                    continue

            loaded_strategies_configs.append(strategy_config_item)
            strategy_params_map[name_unique] = strategy_config_item

            if name_unique not in strategy_signal_counts:
                rebalance = params.get("REBALANCE_ENABLED", False)
                inv = float(params.get("SIMULATED_INVESTMENT_PER_TRADE_USD", 100.0))
                if rebalance:
                    inv = float(params.get("REBALANCE_START_BUY_USD", inv))
                strategy_signal_counts[name_unique] = {
                    "buy_signals_sent": 0,
                    "sell_signals_sent": 0,
                    "current_investment_amount_for_signal": inv,
                    "rebalance_enabled": rebalance,
                    "rebalance_cap_buy_usd": float(
                        params.get("REBALANCE_CAP_BUY_USD", float("inf"))
                    ),
                    "rebalance_win_increase_pct": float(
                        params.get("REBALANCE_WIN_INCREASE_PCT", 0.40)
                    ),
                    "rebalance_loss_decrease_pct": float(
                        params.get("REBALANCE_LOSS_DECREASE_PCT", 0.20)
                    ),
                }
        print(
            f"[LISTENER] Loaded {len(loaded_strategies_configs)} strategies ({len(loaded_ml_components)} ML)."
        )
        return True
    except Exception as e:
        print(f"[CRITICAL] Error loading strategies from {STRATEGIES_FILE_PATH}: {e}.")
        traceback.print_exc()
        return False


# --- Helper: Load/Save Simulation State ---
def save_simulation_state():
    global last_state_save_print_time, active_signals_sent, strategy_signal_counts
    try:
        serializable_active_signals = {}
        for token, strats in active_signals_sent.items():
            serializable_active_signals[token] = {}
            for strat_name, sig_data in strats.items():
                s_sig_data = sig_data.copy()
                for key_time in ["buy_time_utc", "max_hold_time_dt_utc"]:
                    if key_time in s_sig_data and isinstance(
                        s_sig_data[key_time], datetime
                    ):
                        s_sig_data[key_time] = s_sig_data[key_time].isoformat()
                for key, val in s_sig_data.items():
                    if isinstance(val, (np.float32, np.float64)):
                        s_sig_data[key] = float(val)
                    elif isinstance(val, (np.int32, np.int64)):
                        s_sig_data[key] = int(val)
                serializable_active_signals[token][strat_name] = s_sig_data

        serializable_signal_counts = {}
        for strat_name, metrics in strategy_signal_counts.items():
            serializable_signal_counts[strat_name] = {
                k: (
                    float(v)
                    if isinstance(v, (np.float32, np.float64))
                    else (int(v) if isinstance(v, (np.int32, np.int64)) else v)
                )
                for k, v in metrics.items()
            }

        final_state_data = {
            "active_signals_sent": serializable_active_signals,
            "strategy_signal_counts": serializable_signal_counts,
        }
        with open(SIMULATION_STATE_FILE, "w") as f:
            json.dump(final_state_data, f, indent=4)
        current_time_sec = time.time()
        if DEBUG_MODE and (current_time_sec - last_state_save_print_time > 10):
            last_state_save_print_time = current_time_sec
    except Exception as e:
        print(f"[SIM_STATE] Error saving state: {e}")
        traceback.print_exc()


def load_simulation_state():
    global active_signals_sent, strategy_signal_counts, sent_instructions_log_df
    active_signals_sent = {}
    try:
        if os.path.exists(SIMULATION_STATE_FILE):
            with open(SIMULATION_STATE_FILE, "r") as f:
                state_data = json.load(f)
            if isinstance(state_data, dict):
                loaded_signal_counts = state_data.get("strategy_signal_counts", {})
                for strat_n, loaded_m in loaded_signal_counts.items():
                    if strat_n in strategy_signal_counts:
                        for k_m, v_m in loaded_m.items():
                            if k_m in strategy_signal_counts[strat_n]:
                                strategy_signal_counts[strat_n][k_m] = (
                                    float(v_m)
                                    if isinstance(
                                        strategy_signal_counts[strat_n][k_m], float
                                    )
                                    else (
                                        int(v_m)
                                        if isinstance(
                                            strategy_signal_counts[strat_n][k_m], int
                                        )
                                        else v_m
                                    )
                                )

                raw_active_sigs = state_data.get("active_signals_sent", {})
                for token, strats in raw_active_sigs.items():
                    active_signals_sent[token] = {}
                    for strat_n, sig_d in strats.items():
                        if strat_n in strategy_params_map:
                            d_sig = sig_d.copy()
                            for kt in ["buy_time_utc", "max_hold_time_dt_utc"]:
                                if kt in d_sig and isinstance(d_sig[kt], str):
                                    d_sig[kt] = parse_datetime_from_string(d_sig[kt])
                            for knum in [
                                "buy_price",
                                "investment_usd_at_buy",
                                "tp_price",
                                "sl_price",
                                "trailing_sl_pct",
                                "highest_price_since_buy",
                                "current_trailing_sl_price",
                            ]:
                                if knum in d_sig and d_sig[knum] is not None:
                                    try:
                                        d_sig[knum] = float(d_sig[knum])
                                    except (ValueError, TypeError):
                                        d_sig[knum] = None
                            active_signals_sent[token][strat_n] = d_sig
                if DEBUG_MODE:
                    print(
                        f"[DEBUG SIM_STATE] Loaded state. Active Signals: {sum(len(s) for s in active_signals_sent.values())}"
                    )
        if os.path.exists(SENT_INSTRUCTIONS_LOG_FILE):
            sent_instructions_log_df = pd.read_csv(SENT_INSTRUCTIONS_LOG_FILE)
            if "timestamp_utc" in sent_instructions_log_df.columns:
                sent_instructions_log_df["timestamp_utc"] = pd.to_datetime(
                    sent_instructions_log_df["timestamp_utc"], errors="coerce", utc=True
                )
            if DEBUG_MODE:
                print(
                    f"[DEBUG SIM_STATE] Loaded {len(sent_instructions_log_df)} sent instructions."
                )
        else:
            sent_instructions_log_df = pd.DataFrame(
                columns=[
                    "instruction_id",
                    "instruction_type",
                    "strategy_name",
                    "base_strategy_type",
                    "token_mint",
                    "token_symbol",
                    "timestamp_utc",
                    "price_at_signal",
                    "details",
                    "investment_usd_at_buy",
                ]
            )
    except Exception as e:
        print(f"[SIM_STATE] Error loading full state: {e}")
        traceback.print_exc()
        active_signals_sent = {}
        sent_instructions_log_df = pd.DataFrame(
            columns=[
                "instruction_id",
                "instruction_type",
                "strategy_name",
                "base_strategy_type",
                "token_mint",
                "token_symbol",
                "timestamp_utc",
                "price_at_signal",
                "details",
                "investment_usd_at_buy",
            ]
        )
        print("[SIM_STATE] Resetting state due to load error.")


atexit.register(save_simulation_state)


# --- Update Token Price History ---
def update_token_price_history(token_mint, timestamp_utc_live_dt, data_tick_live):
    global token_price_history
    if pd.isna(timestamp_utc_live_dt) or not isinstance(data_tick_live, dict):
        return

    numeric_data_tick = {}
    for k, v_hist in data_tick_live.items():
        if isinstance(v_hist, str):
            try:
                v_fl = float(v_hist)
                numeric_data_tick[k] = int(v_fl) if v_fl.is_integer() else v_fl
            except ValueError:
                numeric_data_tick[k] = v_hist
        elif isinstance(v_hist, (int, float)):
            numeric_data_tick[k] = v_hist
        else:
            numeric_data_tick[k] = v_hist

    new_data_series = pd.Series(numeric_data_tick, name=timestamp_utc_live_dt)

    if token_mint not in token_price_history or token_price_history[token_mint].empty:
        token_price_history[token_mint] = pd.DataFrame([new_data_series])
        token_price_history[token_mint].index.name = "timestamp"
    else:
        existing_df = token_price_history[token_mint]
        new_row_df = pd.DataFrame([new_data_series])
        new_row_df.index.name = "timestamp"

        if timestamp_utc_live_dt in existing_df.index:
            for col in new_row_df.columns:
                if col in existing_df.columns:
                    existing_df.loc[timestamp_utc_live_dt, col] = new_row_df.loc[
                        timestamp_utc_live_dt, col
                    ]
                else:
                    existing_df.loc[timestamp_utc_live_dt, col] = new_row_df.loc[
                        timestamp_utc_live_dt, col
                    ]
        else:
            token_price_history[token_mint] = pd.concat(
                [existing_df, new_row_df]
            ).sort_index()

    cutoff = datetime.now(timezone.utc) - timedelta(
        minutes=TOKEN_PRICE_HISTORY_MAX_AGE_MINUTES
    )
    token_price_history[token_mint] = token_price_history[token_mint][
        token_price_history[token_mint].index >= cutoff
    ]

    if len(token_price_history[token_mint]) > MAX_HISTORY_POINTS_PER_TOKEN:
        token_price_history[token_mint] = token_price_history[token_mint].iloc[
            -MAX_HISTORY_POINTS_PER_TOKEN:
        ]

    if token_price_history[token_mint].index.tz is None:
        token_price_history[token_mint] = token_price_history[token_mint].tz_localize(
            timezone.utc
        )
    elif token_price_history[token_mint].index.tz != timezone.utc:
        token_price_history[token_mint] = token_price_history[token_mint].tz_convert(
            timezone.utc
        )


# --- Strategy Entry Signal Functions (Rule-based) ---
def check_feature_constraints(params_strat, data_point_dict):
    for param_key, required_value in params_strat.items():
        if required_value is None:
            continue
        feature_name = None
        is_min_check = False
        is_max_check = False
        if param_key.startswith("min_"):
            feature_name = param_key[4:]
            is_min_check = True
        elif param_key.startswith("max_"):
            feature_name = param_key[4:]
            is_max_check = True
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
            "model_path",
            "scaler_path",
            "imputation_values_path",
            "imputation_method_note",
            "features_used",
            "prediction_threshold",
        ]
        if feature_name and feature_name not in exclude_from_filter_check:
            feature_value_in_data = data_point_dict.get(feature_name)
            if feature_value_in_data is None or pd.isna(feature_value_in_data):
                return False, f"Feature '{feature_name}' is None/NaN."
            try:
                actual_value_num = float(feature_value_in_data)
                required_value_num = float(required_value)
                if is_min_check and actual_value_num < required_value_num:
                    return (
                        False,
                        f"{feature_name} ({actual_value_num:.4f}) < min ({required_value_num:.4f}).",
                    )
                if is_max_check and actual_value_num > required_value_num:
                    return (
                        False,
                        f"{feature_name} ({actual_value_num:.4f}) > max ({required_value_num:.4f}).",
                    )
            except (ValueError, TypeError):
                return (
                    False,
                    f"Cannot compare '{feature_value_in_data}' with '{required_value}' for '{feature_name}' (type error).",
                )
    return True, ""


def get_entry_signal_live_pf_dip_buy(
    params_strat, token_mint_live, current_tick_data, token_history_df_live
):
    monitoring_seconds = params_strat.get("SECONDS_TO_WAIT_BEFORE_BUY", 30)
    dip_target_pct = params_strat.get("DIP_PERCENTAGE_FROM_PEAK_TO_BUY", 0.2)
    recovery_target_pct = params_strat.get("MIN_RECOVERY_AFTER_DIP_PCT", 0.02)
    price_col = "current_usd_price_ws"
    if (
        token_history_df_live.empty
        or len(token_history_df_live) < 5
        or price_col not in token_history_df_live.columns
        or price_col not in current_tick_data
    ):
        return None, None, None
    current_tick_time = parse_datetime_from_string(
        current_tick_data.get("report_timestamp_utc")
    )
    current_price = current_tick_data.get(price_col)
    if not current_tick_time or current_price is None or pd.isna(current_price):
        return None, None, None
    token_start_info = active_listener_internal_tokens.get(token_mint_live)
    token_start_time_proxy = (
        token_start_info["start_time"]
        if token_start_info and "start_time" in token_start_info
        else token_history_df_live.index.min()
    )
    if pd.isna(token_start_time_proxy):
        return None, None, None
    signal_check_start_time = token_start_time_proxy + timedelta(
        seconds=monitoring_seconds
    )
    if current_tick_time < signal_check_start_time:
        return None, None, None

    # Peak should be identified from history up to the point where we start checking for signals,
    # or more broadly, relevant history for the dip logic.
    # The original logic checks for peak within history <= signal_check_start_time.
    # This means the "peak" is fixed after `monitoring_seconds` from token start.
    # A more dynamic peak would be from `token_history_df_live[token_history_df_live.index < current_tick_time]`
    # For now, maintaining the original interpretation.
    history_for_peak = token_history_df_live[
        token_history_df_live.index <= signal_check_start_time
    ]
    if history_for_peak.empty or price_col not in history_for_peak.columns:
        return None, None, None
    peak_price = history_for_peak[price_col].max()
    if pd.isna(peak_price) or peak_price <= 1e-18:
        return None, None, None

    peak_timestamps = history_for_peak[history_for_peak[price_col] == peak_price].index
    if peak_timestamps.empty:
        return None, None, None
    peak_time = peak_timestamps[-1]  # Time of the identified peak

    target_dip_price = peak_price * (1 - dip_target_pct)

    # We are interested in the price action *after* this `peak_time`.
    # Combine historical data after the peak with the current tick data.
    history_after_peak = token_history_df_live[
        (token_history_df_live.index > peak_time)
        & (token_history_df_live.index < current_tick_time)
    ]
    current_tick_series = pd.Series(current_tick_data, name=current_tick_time)
    # Ensure current_tick_series is a DataFrame for concat
    current_tick_df_for_concat = pd.DataFrame([current_tick_series])
    current_tick_df_for_concat.index.name = "timestamp"

    data_since_peak_for_dip_check = pd.concat(
        [history_after_peak, current_tick_df_for_concat]
    )

    if (
        data_since_peak_for_dip_check.empty
        or price_col not in data_since_peak_for_dip_check.columns
    ):
        return None, None, None

    lowest_price_since_peak = data_since_peak_for_dip_check[price_col].min()
    if pd.isna(lowest_price_since_peak):
        return None, None, None

    if (
        lowest_price_since_peak <= target_dip_price
    ):  # Condition 1: Price dipped below target
        recovery_threshold = lowest_price_since_peak * (1 + recovery_target_pct)
        if (
            current_price >= recovery_threshold
        ):  # Condition 2: Price recovered from the lowest point of that dip
            passed_filters, _ = check_feature_constraints(
                params_strat, current_tick_data
            )
            if passed_filters:
                return (
                    current_tick_data.get("report_timestamp_utc"),
                    current_price,
                    current_tick_data,
                )
    return None, None, None


def get_entry_signal_live_percent_down_buy(
    params_strat, token_mint_live, current_tick_data, token_history_df_live
):
    pct_down = params_strat.get("PERCENT_DOWN_TO_BUY_FROM_RECENT_HIGH")
    lookback_seconds = params_strat.get("LOOKBACK_FOR_RECENT_HIGH_SECONDS")
    min_recovery_pct = params_strat.get("MIN_RECOVERY_AFTER_PERCENT_DOWN_PCT")
    wait_seconds_strat = params_strat.get("SECONDS_TO_WAIT_BEFORE_BUY", 5)
    price_col = "current_usd_price_ws"
    velocity_col = "price_velocity_30s_pct"

    if (
        pct_down is None
        or lookback_seconds is None
        or min_recovery_pct is None
        or token_history_df_live.empty
        or price_col not in token_history_df_live.columns
        or price_col not in current_tick_data
        or velocity_col not in current_tick_data
    ):
        return None, None, None

    current_tick_time = parse_datetime_from_string(
        current_tick_data.get("report_timestamp_utc")
    )
    current_price = current_tick_data.get(price_col)
    current_velocity = current_tick_data.get(velocity_col, 0)

    if (
        not current_tick_time
        or current_price is None
        or pd.isna(current_price)
        or pd.isna(current_velocity)
    ):
        return None, None, None

    token_start_info = active_listener_internal_tokens.get(token_mint_live)
    token_start_time_proxy = (
        token_start_info["start_time"]
        if token_start_info and "start_time" in token_start_info
        else token_history_df_live.index.min()
    )
    if pd.isna(token_start_time_proxy):
        return None, None, None

    decision_evaluation_start_time = token_start_time_proxy + timedelta(
        seconds=wait_seconds_strat
    )
    if current_tick_time < decision_evaluation_start_time:
        return None, None, None

    lookback_start_time = current_tick_time - timedelta(seconds=lookback_seconds)
    data_in_lookback = token_history_df_live.loc[
        (token_history_df_live.index >= lookback_start_time)
        & (token_history_df_live.index < current_tick_time)
    ]
    if data_in_lookback.empty or price_col not in data_in_lookback.columns:
        return None, None, None

    recent_high_price = data_in_lookback[price_col].max()
    if pd.isna(recent_high_price) or recent_high_price <= 1e-18:
        return None, None, None

    target_buy_price_after_dip = recent_high_price * (1 - pct_down)

    recovery_velocity_threshold = (
        (min_recovery_pct / 10.0) if min_recovery_pct > 0 else 0.0001
    )

    if (
        current_price <= target_buy_price_after_dip
        and current_velocity >= recovery_velocity_threshold
    ):
        passed_filters, _ = check_feature_constraints(params_strat, current_tick_data)
        if passed_filters:
            return (
                current_tick_data.get("report_timestamp_utc"),
                current_price,
                current_tick_data,
            )

    return None, None, None


def get_entry_signal_live_scalp(
    params_strat, token_mint_live, current_tick_data, token_history_df_live
):
    wait_seconds = params_strat.get("SECONDS_TO_WAIT_BEFORE_BUY", 5)
    min_vel_for_scalp = params_strat.get("min_price_velocity_30s_pct", 0.001)
    if pd.isna(min_vel_for_scalp):
        min_vel_for_scalp = 0.001

    current_velocity = current_tick_data.get("price_velocity_30s_pct")
    current_price = current_tick_data.get("current_usd_price_ws")
    current_tick_time = parse_datetime_from_string(
        current_tick_data.get("report_timestamp_utc")
    )

    if (
        current_price is None
        or pd.isna(current_price)
        or current_velocity is None
        or pd.isna(current_velocity)
        or not current_tick_time
    ):
        return None, None, None

    token_start_info = active_listener_internal_tokens.get(token_mint_live)
    token_start_time_proxy = (
        token_start_info["start_time"]
        if token_start_info and "start_time" in token_start_info
        else (
            token_history_df_live.index.min()
            if not token_history_df_live.empty
            else None
        )
    )
    if pd.isna(token_start_time_proxy):
        return None, None, None

    signal_check_time = token_start_time_proxy + timedelta(seconds=wait_seconds)

    if current_tick_time >= signal_check_time and current_velocity > min_vel_for_scalp:
        passed_filters, _ = check_feature_constraints(params_strat, current_tick_data)
        if passed_filters:
            return (
                current_tick_data.get("report_timestamp_utc"),
                current_price,
                current_tick_data,
            )

    return None, None, None


def get_entry_signal_live_fibonacci_proxy(
    params_strat, token_mint_live, current_tick_data, token_history_df_live
):
    lookback_seconds = params_strat.get("LOOKBACK_FOR_SWING_HIGH_LOW_SECONDS", 120)
    fib_level_pct_down = params_strat.get("FIB_ENTRY_LEVEL_PCT_DOWN_FROM_HIGH", 0.618)
    min_recovery_pct = params_strat.get("MIN_RECOVERY_AFTER_FIB_PCT", 0.01)
    wait_seconds_strat = params_strat.get("SECONDS_TO_WAIT_BEFORE_BUY", 10)
    price_col = "current_usd_price_ws"
    velocity_col = "price_velocity_30s_pct"

    if (
        fib_level_pct_down is None
        or token_history_df_live.empty
        or len(token_history_df_live) < 10
        or price_col not in token_history_df_live.columns
        or price_col not in current_tick_data
        or velocity_col not in current_tick_data
    ):
        return None, None, None

    current_tick_time = parse_datetime_from_string(
        current_tick_data.get("report_timestamp_utc")
    )
    current_price = current_tick_data.get(price_col)
    current_velocity = current_tick_data.get(velocity_col, 0)

    if (
        not current_tick_time
        or current_price is None
        or pd.isna(current_price)
        or pd.isna(current_velocity)
    ):
        return None, None, None

    token_start_info = active_listener_internal_tokens.get(token_mint_live)
    token_start_time_proxy = (
        token_start_info["start_time"]
        if token_start_info and "start_time" in token_start_info
        else token_history_df_live.index.min()
    )
    if pd.isna(token_start_time_proxy):
        return None, None, None

    decision_evaluation_start_time = token_start_time_proxy + timedelta(
        seconds=wait_seconds_strat
    )
    if current_tick_time < decision_evaluation_start_time:
        return None, None, None

    lookback_start_time = current_tick_time - timedelta(seconds=lookback_seconds)
    data_in_lookback = token_history_df_live.loc[
        (token_history_df_live.index >= lookback_start_time)
        & (token_history_df_live.index < current_tick_time)
    ]

    if (
        data_in_lookback.empty
        or len(data_in_lookback) < 2
        or price_col not in data_in_lookback.columns
    ):
        return None, None, None

    swing_high_price = data_in_lookback[price_col].max()
    if pd.isna(swing_high_price) or swing_high_price <= 1e-18:
        return None, None, None

    target_entry_price_fib = swing_high_price * (1 - fib_level_pct_down)

    recovery_velocity_threshold = (
        (min_recovery_pct / 10.0) if min_recovery_pct > 0 else 0.0001
    )

    if (
        current_price <= target_entry_price_fib
        and current_velocity >= recovery_velocity_threshold
    ):
        passed_filters, _ = check_feature_constraints(params_strat, current_tick_data)
        if passed_filters:
            return (
                current_tick_data.get("report_timestamp_utc"),
                current_price,
                current_tick_data,
            )

    return None, None, None


# --- Send Instruction to Sniper Bot ---
async def send_instruction_to_sniper(instruction):
    global sniper_writer
    if sniper_writer is None or sniper_writer.is_closing():
        return False
    try:
        instruction_json = json.dumps(instruction, default=str) + "\n"
        sniper_writer.write(instruction_json.encode("utf-8"))
        await sniper_writer.drain()
        if DEBUG_MODE:
            print(
                f"[SNIPER_COMMS] Sent: {instruction['type']} for {instruction.get('token_symbol', instruction.get('token_mint'))}"
            )
        return True
    except Exception as e:
        print(f"[SNIPER_COMMS] Error sending: {e}")
        sniper_writer = None
        return False


# --- DexScreener Status Checker ---
async def check_dexscreener_status(token_mint, chain_id):
    global token_dexscreener_status

    current_task_instance = asyncio.current_task()
    entry = token_dexscreener_status.get(token_mint)

    if (
        entry
        and entry.get("fetch_task")
        and entry.get("fetch_task") is not current_task_instance
    ):
        if not entry.get("fetch_task").done():
            print(
                f"[DEXSCREENER_WARN] Existing active task found for {token_mint} while starting new one. This shouldn't happen often."
            )

    start_time = datetime.now(timezone.utc)
    token_dexscreener_status[token_mint] = {
        "status": "pending",
        "last_checked": None,
        "fetch_task": current_task_instance,
        "start_time": start_time,
        "chain_id": chain_id,
    }
    if DEBUG_MODE:
        print(
            f"[DEXSCREENER] Started monitoring {token_mint} on {chain_id}. Task: {id(current_task_instance)}"
        )

    try:
        async with aiohttp.ClientSession() as session:
            while True:
                if (
                    datetime.now(timezone.utc)
                    - token_dexscreener_status[token_mint]["start_time"]
                ) > timedelta(minutes=DEXSCREENER_FETCH_TIMEOUT_MINUTES):
                    if token_dexscreener_status[token_mint]["status"] == "pending":
                        token_dexscreener_status[token_mint][
                            "status"
                        ] = "failed_timeout"
                        print(
                            f"[DEXSCREENER] Token {token_mint} timed out after {DEXSCREENER_FETCH_TIMEOUT_MINUTES} mins. Status: failed_timeout."
                        )
                    break

                endpoint_url = DEXSCREENER_API_ENDPOINT_TEMPLATE.format(
                    chainId=chain_id, tokenAddress=token_mint
                )
                try:
                    if DEBUG_MODE:
                        print(
                            f"[DEXSCREENER_FETCH] Checking {token_mint} at {endpoint_url}"
                        )
                    async with session.get(endpoint_url, timeout=10) as response:
                        response.raise_for_status()
                        data = await response.json()
                        token_dexscreener_status[token_mint]["last_checked"] = (
                            datetime.now(timezone.utc)
                        )

                        is_approved = False
                        if isinstance(data, list):
                            for item in data:
                                if (
                                    isinstance(item, dict)
                                    and item.get("type") == "tokenProfile"
                                    and item.get("status") == "approved"
                                ):
                                    is_approved = True
                                    break
                        elif isinstance(data, dict):
                            if (
                                data.get("type") == "tokenProfile"
                                and data.get("status") == "approved"
                            ):
                                is_approved = True

                        if is_approved:
                            token_dexscreener_status[token_mint]["status"] = "approved"
                            if DEBUG_MODE:
                                print(f"[DEXSCREENER] Token {token_mint} is APPROVED.")
                            break
                        else:
                            if DEBUG_MODE:
                                print(
                                    f"[DEXSCREENER] Token {token_mint} not yet approved. Response: {str(data)[:200]}"
                                )

                except aiohttp.ClientResponseError as e:
                    print(
                        f"[DEXSCREENER] HTTP Error for {token_mint} ({e.status}): {e.message}. URL: {endpoint_url}. Retrying..."
                    )
                except aiohttp.ClientError as e:
                    print(
                        f"[DEXSCREENER] Client Error for {token_mint}: {e}. URL: {endpoint_url}. Retrying..."
                    )
                except json.JSONDecodeError as e:
                    raw_resp_text = "Unknown (error during text read)"
                    try:
                        raw_resp_text = await response.text()
                    except:
                        pass
                    print(
                        f"[DEXSCREENER] JSON Decode Error for {token_mint}: {e}. Raw: {raw_resp_text[:200]}. URL: {endpoint_url}. Retrying..."
                    )
                except asyncio.TimeoutError:
                    print(
                        f"[DEXSCREENER] Request timeout for {token_mint}. URL: {endpoint_url}. Retrying..."
                    )
                except Exception as e:
                    print(
                        f"[DEXSCREENER] Error fetching status for {token_mint}: {e}. URL: {endpoint_url}. Retrying..."
                    )
                    if DEBUG_MODE:
                        traceback.print_exc()

                if token_dexscreener_status[token_mint]["status"] == "pending":
                    await asyncio.sleep(DEXSCREENER_FETCH_INTERVAL_SECONDS)
                else:
                    break
    except asyncio.CancelledError:
        print(f"[DEXSCREENER] Task for {token_mint} cancelled.")
        raise
    finally:
        if token_mint in token_dexscreener_status:
            if (
                token_dexscreener_status[token_mint].get("fetch_task")
                is current_task_instance
            ):
                token_dexscreener_status[token_mint]["fetch_task"] = None
                if DEBUG_MODE:
                    print(
                        f"[DEXSCREENER] Task {id(current_task_instance)} for {token_mint} cleaned up from status dict."
                    )
        if DEBUG_MODE:
            print(
                f"[DEXSCREENER] Stopped/Completed monitoring {token_mint}. Final status: {token_dexscreener_status.get(token_mint, {}).get('status', 'unknown')}"
            )


# --- Main Simulation Logic ---
async def process_token_update(token_mint, token_symbol, token_current_data_live):
    global active_signals_sent, sent_instructions_log_df, strategy_signal_counts, loaded_ml_components, token_price_history, token_dexscreener_status

    now_utc_live_str = token_current_data_live.get("report_timestamp_utc")
    now_utc_live = parse_datetime_from_string(now_utc_live_str) or datetime.now(
        timezone.utc
    )
    current_price_live = token_current_data_live.get("current_usd_price_ws")

    if current_price_live is None or pd.isna(current_price_live):
        if DEBUG_MODE:
            print(f"[PROCESS_SKIP] No price for {token_symbol} ({token_mint[:6]})")
        return

    update_token_price_history(token_mint, now_utc_live, token_current_data_live)
    current_token_full_history_df = token_price_history.get(token_mint, pd.DataFrame())

    if DEBUG_MODE and time.time() - last_debug_print_times.get(token_mint, 0) > 10:
        print(
            f"[PROCESS] {token_symbol} ({token_mint[:6]}) at {now_utc_live.strftime('%H:%M:%S')}: ${current_price_live:.6f}. Hist pts: {len(current_token_full_history_df)}"
        )
        last_debug_print_times[token_mint] = time.time()

    for strategy_name_unique_live, strategy_full_config in strategy_params_map.items():
        strategy_params_live = strategy_full_config.get("parameters", {})
        base_strategy_type_from_config = strategy_full_config.get(
            "base_strategy_type", "Unknown"
        )

        if token_mint not in active_signals_sent:
            active_signals_sent[token_mint] = {}

        if strategy_name_unique_live not in active_signals_sent.get(
            token_mint, {}
        ):  # Potential Buy Path
            buy_signal_time_iso, buy_signal_price, buy_decision_data = None, None, None
            is_ml_strategy = base_strategy_type_from_config.startswith("ML_")
            buy_prob = None  # For logging

            if is_ml_strategy:
                if strategy_name_unique_live in loaded_ml_components:
                    ml_comps = loaded_ml_components[strategy_name_unique_live]
                    model, scaler = ml_comps["model"], ml_comps["scaler"]
                    features_to_use, pred_thresh = (
                        ml_comps["features_used"],
                        ml_comps["prediction_threshold"],
                    )

                    live_feature_values = {
                        feat: token_current_data_live.get(feat)
                        for feat in features_to_use
                    }
                    current_features_df = pd.DataFrame(
                        [live_feature_values],
                        index=[now_utc_live],
                        columns=features_to_use,
                    )

                    for col in features_to_use:
                        if current_features_df[col].isnull().any():
                            if (
                                not current_token_full_history_df.empty
                                and col in current_token_full_history_df.columns
                            ):
                                relevant_history = current_token_full_history_df[
                                    current_token_full_history_df.index <= now_utc_live
                                ][col].dropna()
                                if not relevant_history.empty:
                                    current_features_df[col] = current_features_df[
                                        col
                                    ].fillna(relevant_history.median())
                    current_features_df.fillna(0, inplace=True)

                    try:
                        features_for_prediction = current_features_df
                        if scaler:
                            scaler_feature_order = getattr(
                                scaler, "feature_names_in_", features_to_use
                            )
                            features_for_prediction_aligned_scaler = (
                                features_for_prediction[scaler_feature_order]
                            )
                            scaled_live_features = scaler.transform(
                                features_for_prediction_aligned_scaler
                            )
                            features_for_prediction = pd.DataFrame(
                                scaled_live_features,
                                columns=scaler_feature_order,
                                index=current_features_df.index,
                            )

                        model_feature_order = getattr(
                            model, "feature_names_in_", features_to_use
                        )
                        features_for_prediction_aligned_model = features_for_prediction[
                            model_feature_order
                        ]

                        buy_prob = model.predict_proba(
                            features_for_prediction_aligned_model
                        )[0, 1]

                        if buy_prob >= pred_thresh:
                            buy_signal_time_iso = now_utc_live.isoformat()
                            buy_signal_price = current_price_live
                            buy_decision_data = token_current_data_live
                            if DEBUG_MODE:
                                print(
                                    f"[ML_BUY_SIGNAL] Strat: {strategy_name_unique_live}, Token: {token_symbol} ({token_mint[:6]}), Prob: {buy_prob:.3f} >= Thresh: {pred_thresh:.2f}"
                                )
                    except Exception as e:
                        if DEBUG_MODE:
                            print(
                                f"[ML_PREDICT_ERROR] {strategy_name_unique_live} for {token_symbol} ({token_mint[:6]}): {e}"
                            )
                        continue
                else:
                    if DEBUG_MODE:
                        print(
                            f"[ML_SKIP] Components not loaded for {strategy_name_unique_live}"
                        )
                    continue

            elif base_strategy_type_from_config == "PF_DipBuy":
                buy_signal_time_iso, buy_signal_price, buy_decision_data = (
                    get_entry_signal_live_pf_dip_buy(
                        strategy_params_live,
                        token_mint,
                        token_current_data_live,
                        current_token_full_history_df,
                    )
                )
            elif base_strategy_type_from_config == "PercentDownBuy":
                buy_signal_time_iso, buy_signal_price, buy_decision_data = (
                    get_entry_signal_live_percent_down_buy(
                        strategy_params_live,
                        token_mint,
                        token_current_data_live,
                        current_token_full_history_df,
                    )
                )
            elif base_strategy_type_from_config == "Scalp":
                buy_signal_time_iso, buy_signal_price, buy_decision_data = (
                    get_entry_signal_live_scalp(
                        strategy_params_live,
                        token_mint,
                        token_current_data_live,
                        current_token_full_history_df,
                    )
                )
            elif base_strategy_type_from_config == "FibonacciProxy":
                buy_signal_time_iso, buy_signal_price, buy_decision_data = (
                    get_entry_signal_live_fibonacci_proxy(
                        strategy_params_live,
                        token_mint,
                        token_current_data_live,
                        current_token_full_history_df,
                    )
                )

            if (
                buy_decision_data
                and buy_signal_price is not None
                and not pd.isna(buy_signal_price)
            ):
                current_market_cap_raw = buy_decision_data.get("calculated_mcap_ws")
                current_volume_5m_raw = buy_decision_data.get("dexs_volume_m5")

                try:
                    current_market_cap = (
                        float(current_market_cap_raw)
                        if current_market_cap_raw is not None
                        else None
                    )
                except (ValueError, TypeError):
                    if DEBUG_MODE:
                        print(
                            f"[FILTER_DEBUG] Token {token_symbol} ({token_mint[:6]}): Invalid market_cap value '{current_market_cap_raw}'"
                        )
                    current_market_cap = None

                try:
                    current_volume_5m = (
                        float(current_volume_5m_raw)
                        if current_volume_5m_raw is not None
                        else None
                    )
                except (ValueError, TypeError):
                    if DEBUG_MODE:
                        print(
                            f"[FILTER_DEBUG] Token {token_symbol} ({token_mint[:6]}): Invalid volume_5m value '{current_volume_5m_raw}'"
                        )
                    current_volume_5m = None

                if current_market_cap is None:
                    if DEBUG_MODE:
                        print(
                            f"[FILTER_SKIP_BUY] Token {token_symbol} ({token_mint[:6]}): MCAP data missing. Skipping buy for strat {strategy_name_unique_live}."
                        )
                    continue
                if current_market_cap < MIN_MARKET_CAP_FILTER:
                    if DEBUG_MODE:
                        print(
                            f"[FILTER_SKIP_BUY] Token {token_symbol} ({token_mint[:6]}): MCAP {current_market_cap:.0f} < MIN_MCAP_FILTER ({MIN_MARKET_CAP_FILTER}). Skipping buy for strat {strategy_name_unique_live}."
                        )
                    continue

                if (
                    MAX_MARKET_CAP_FILTER is not None
                    and current_market_cap > MAX_MARKET_CAP_FILTER
                ):
                    if DEBUG_MODE:
                        print(
                            f"[FILTER_SKIP_BUY] Token {token_symbol} ({token_mint[:6]}): MCAP {current_market_cap:.0f} > MAX_MCAP_FILTER ({MAX_MARKET_CAP_FILTER}). Skipping buy for strat {strategy_name_unique_live}."
                        )
                    continue

                if current_volume_5m is None:
                    if DEBUG_MODE:
                        print(
                            f"[FILTER_SKIP_BUY] Token {token_symbol} ({token_mint[:6]}): Volume_5m data missing. Skipping buy for strat {strategy_name_unique_live}."
                        )
                    continue
                if current_volume_5m < MIN_VOLUME_5M_FILTER:
                    if DEBUG_MODE:
                        print(
                            f"[FILTER_SKIP_BUY] Token {token_symbol} ({token_mint[:6]}): Volume_5m {current_volume_5m:.0f} < MIN_VOLUME_5M_FILTER ({MIN_VOLUME_5M_FILTER}). Skipping buy for strat {strategy_name_unique_live}."
                        )
                    continue

                dex_status_info = token_dexscreener_status.get(token_mint)
                if not dex_status_info:
                    if DEBUG_MODE:
                        print(
                            f"[FILTER_SKIP_BUY] Token {token_symbol} ({token_mint[:6]}): DexScreener status not available. Skipping buy for strat {strategy_name_unique_live}."
                        )
                    continue
                current_dex_status = dex_status_info.get("status")
                if current_dex_status != "approved":
                    if DEBUG_MODE:
                        print(
                            f"[FILTER_SKIP_BUY] Token {token_symbol} ({token_mint[:6]}): DexScreener status is '{current_dex_status}' (not 'approved'). Skipping buy for strat {strategy_name_unique_live}."
                        )
                    continue

                actual_buy_ts_obj = (
                    parse_datetime_from_string(buy_signal_time_iso) or now_utc_live
                )
                buy_price_final = buy_signal_price
                strat_counts = strategy_signal_counts.get(strategy_name_unique_live)
                if not strat_counts:
                    continue

                investment = strat_counts["current_investment_amount_for_signal"]
                if investment <= 0 or pd.isna(investment):
                    continue

                tp = strategy_params_live.get("TAKE_PROFIT_PERCENTAGE", 0.2)
                sl = strategy_params_live.get("STOP_LOSS_PERCENTAGE", 0.1)
                tsl_pct = strategy_params_live.get("TRAILING_STOP_LOSS_PCT")
                hold_s = strategy_params_live.get("SECONDS_TO_HOLD_BEFORE_SELL", 300)

                tp_price = buy_price_final * (1 + tp)
                sl_price = buy_price_final * (1 - sl)
                if sl_price <= 1e-9 and buy_price_final > 0:
                    sl_price = buy_price_final * 0.001

                buy_instr_details_log = {
                    "trigger_data_keys": list(buy_decision_data.keys())[:5]
                }
                if is_ml_strategy and buy_prob is not None:
                    buy_instr_details_log["ml_prob"] = float(buy_prob)

                instr_details = {
                    "tp_price": tp_price,
                    "sl_price": sl_price,
                    "trailing_sl_pct": tsl_pct,
                    "expected_hold_seconds": hold_s,
                    "buy_signal_log_info": buy_instr_details_log,
                }
                buy_instr = {
                    "type": "BUY_INSTRUCTION",
                    "instruction_id": f"BUY_{strategy_name_unique_live.replace(' ', '_')[:20]}_{token_mint[:6]}_{int(actual_buy_ts_obj.timestamp())}",
                    "strategy_name": strategy_name_unique_live,
                    "base_strategy_type": base_strategy_type_from_config,
                    "token_mint": token_mint,
                    "token_symbol": token_symbol,
                    "buy_price_target": buy_price_final,
                    "investment_usd": investment,
                    "timestamp_utc": actual_buy_ts_obj.isoformat(),
                    "details": instr_details,
                }

                if await send_instruction_to_sniper(buy_instr):
                    active_signals_sent[token_mint][strategy_name_unique_live] = {
                        "buy_price": buy_price_final,
                        "buy_time_utc": actual_buy_ts_obj,
                        "investment_usd_at_buy": investment,
                        "tp_price": tp_price,
                        "sl_price": sl_price,
                        "trailing_sl_active": tsl_pct is not None and tsl_pct > 0,
                        "trailing_sl_pct": tsl_pct,
                        "highest_price_since_buy": buy_price_final,
                        "current_trailing_sl_price": (
                            buy_price_final * (1 - tsl_pct)
                            if tsl_pct and tsl_pct > 0
                            else 0
                        ),
                        "max_hold_time_dt_utc": actual_buy_ts_obj
                        + timedelta(seconds=hold_s),
                    }
                    strat_counts["buy_signals_sent"] += 1
                    log_entry = {
                        k: buy_instr[k]
                        for k in [
                            "instruction_id",
                            "strategy_name",
                            "base_strategy_type",
                            "token_mint",
                            "token_symbol",
                            "timestamp_utc",
                        ]
                    }
                    log_entry.update(
                        {
                            "instruction_type": "BUY",
                            "price_at_signal": buy_price_final,
                            "details": json.dumps(instr_details, default=str),
                            "investment_usd_at_buy": investment,
                        }
                    )
                    sent_instructions_log_df = pd.concat(
                        [sent_instructions_log_df, pd.DataFrame([log_entry])],
                        ignore_index=True,
                    )
                    save_simulation_state()
                    try:
                        sent_instructions_log_df.to_csv(
                            SENT_INSTRUCTIONS_LOG_FILE, index=False
                        )
                    except Exception as e:
                        print(f"[LOG_ERROR] CSV (buy): {e}")

        elif strategy_name_unique_live in active_signals_sent.get(token_mint, {}):
            active_sig = active_signals_sent[token_mint][strategy_name_unique_live]
            sig_buy_p, sig_inv, sig_tp_p, sig_sl_p = (
                active_sig.get("buy_price"),
                active_sig.get("investment_usd_at_buy"),
                active_sig.get("tp_price"),
                active_sig.get("sl_price"),
            )
            sig_tsl_active, sig_tsl_pct = active_sig.get(
                "trailing_sl_active", False
            ), active_sig.get("trailing_sl_pct")
            sig_high_p, sig_curr_tsl_p = active_sig.get(
                "highest_price_since_buy"
            ), active_sig.get("current_trailing_sl_price")
            sig_max_hold = active_sig.get("max_hold_time_dt_utc")

            if any(
                v is None
                for v in [sig_buy_p, sig_inv, sig_tp_p, sig_sl_p, sig_max_hold]
            ):
                if DEBUG_MODE:
                    print(
                        f"[SELL_SKIP] Missing data in active_sig for {token_symbol} strat {strategy_name_unique_live}"
                    )
                continue

            exit_trig, exit_rsn, sell_p_sig = False, None, current_price_live

            if sig_tsl_active:
                if current_price_live > sig_high_p:
                    active_sig["highest_price_since_buy"] = current_price_live
                if sig_tsl_pct and sig_tsl_pct > 0:
                    new_tsl = active_sig["highest_price_since_buy"] * (1 - sig_tsl_pct)
                    effective_sl = (
                        sig_sl_p if sig_sl_p is not None and sig_sl_p > 1e-9 else 0
                    )
                    active_sig["current_trailing_sl_price"] = max(new_tsl, effective_sl)
                    sig_curr_tsl_p = active_sig["current_trailing_sl_price"]

            if current_price_live >= sig_tp_p:
                exit_trig, exit_rsn = True, "TP_SIM"
            elif current_price_live <= sig_sl_p:
                exit_trig, exit_rsn = True, "SL_SIM"
            elif (
                sig_tsl_active
                and sig_curr_tsl_p is not None
                and sig_curr_tsl_p > 1e-9
                and current_price_live <= sig_curr_tsl_p
            ):
                exit_trig, exit_rsn = True, "TrailingSL_SIM"
            elif now_utc_live >= sig_max_hold:
                exit_trig, exit_rsn = True, "TimeExit_SIM"

            if exit_trig:
                sell_instr = {
                    "type": "SELL_INSTRUCTION",
                    "instruction_id": f"SELL_{strategy_name_unique_live.replace(' ', '_')[:20]}_{token_mint[:6]}_{int(now_utc_live.timestamp())}",
                    "strategy_name": strategy_name_unique_live,
                    "base_strategy_type": base_strategy_type_from_config,
                    "token_mint": token_mint,
                    "token_symbol": token_symbol,
                    "sell_price_target": sell_p_sig,
                    "reason": exit_rsn,
                    "original_buy_price_at_signal": sig_buy_p,
                    "original_investment_usd": sig_inv,
                    "timestamp_utc": now_utc_live.isoformat(),
                    "details": {"message": f"Sell: {exit_rsn}"},
                }
                if await send_instruction_to_sniper(sell_instr):
                    sim_pnl_pct = (
                        ((sell_p_sig - sig_buy_p) / sig_buy_p) if sig_buy_p > 0 else 0
                    )
                    sim_pnl_usd = sim_pnl_pct * sig_inv
                    strat_counts = strategy_signal_counts.get(strategy_name_unique_live)
                    if strat_counts and strat_counts.get("rebalance_enabled", False):
                        curr_inv = strat_counts["current_investment_amount_for_signal"]
                        win_inc, loss_dec, cap = (
                            strat_counts.get("rebalance_win_increase_pct", 0.4),
                            strat_counts.get("rebalance_loss_decrease_pct", 0.2),
                            strat_counts.get("rebalance_cap_buy_usd", float("inf")),
                        )
                        if sim_pnl_usd > 0:
                            curr_inv *= 1 + win_inc
                        elif sim_pnl_usd < 0:
                            curr_inv *= 1 - loss_dec
                        strat_counts["current_investment_amount_for_signal"] = max(
                            1.0, min(curr_inv, cap)
                        )

                    del active_signals_sent[token_mint][strategy_name_unique_live]
                    if not active_signals_sent[token_mint]:
                        del active_signals_sent[token_mint]
                    if strat_counts:
                        strat_counts["sell_signals_sent"] += 1

                    log_entry = {
                        k: sell_instr[k]
                        for k in [
                            "instruction_id",
                            "strategy_name",
                            "base_strategy_type",
                            "token_mint",
                            "token_symbol",
                            "timestamp_utc",
                        ]
                    }
                    log_entry.update(
                        {
                            "instruction_type": "SELL",
                            "price_at_signal": sell_p_sig,
                            "details": json.dumps(sell_instr["details"], default=str),
                            "investment_usd_at_buy": sig_inv,
                        }
                    )
                    sent_instructions_log_df = pd.concat(
                        [sent_instructions_log_df, pd.DataFrame([log_entry])],
                        ignore_index=True,
                    )
                    save_simulation_state()
                    try:
                        sent_instructions_log_df.to_csv(
                            SENT_INSTRUCTIONS_LOG_FILE, index=False
                        )
                    except Exception as e:
                        print(f"[LOG_ERROR] CSV (sell): {e}")


# --- connect_to_sniper_bot, connect_to_data_server, main_listener_entry_point ---
async def connect_to_sniper_bot():
    global sniper_writer, sniper_reader
    while True:
        if sniper_writer is not None and not sniper_writer.is_closing():
            await asyncio.sleep(SNIPER_CONNECTION_RETRY_DELAY * 2)
            continue
        try:
            if DEBUG_MODE:
                print(f"[SNIPER_COMMS] Attempting connect: {SNIPER_HOST}:{SNIPER_PORT}")
            sniper_reader, sniper_writer = await asyncio.open_connection(
                SNIPER_HOST, SNIPER_PORT
            )
            print("[SNIPER_COMMS] Connected to sniper bot successfully!")
        except Exception as e:
            print(
                f"[SNIPER_COMMS] Error connecting: {e}. Retrying in {SNIPER_CONNECTION_RETRY_DELAY}s..."
            )
            sniper_writer, sniper_reader = None, None
            await asyncio.sleep(SNIPER_CONNECTION_RETRY_DELAY)


async def connect_to_data_server():
    global active_listener_internal_tokens, token_price_history, token_dexscreener_status, sent_instructions_log_df
    if not load_strategies():
        print("[LISTENER] Failed to load strategies. Exiting.")
        return
    load_simulation_state()
    print(
        f"[LISTENER] Initial state loaded. Active signals: {sum(len(v) for v in active_signals_sent.values())}, Strats: {len(strategy_signal_counts)}"
    )

    print(f"[DATA_SERVER] Connecting to data server at {SERVER_HOST}:{SERVER_PORT}...")
    while True:
        reader, ds_writer = None, None
        try:
            reader, ds_writer = await asyncio.open_connection(SERVER_HOST, SERVER_PORT)
            print(f"[DATA_SERVER] Connected to data server!")

            while True:
                token_mint = None
                try:
                    data = await reader.readline()
                    if not data:
                        print("[DATA_SERVER] Server closed connection.")
                        break
                    message_str = data.decode("utf-8", errors="ignore").strip()
                    if not message_str:
                        continue

                    message_dict = json.loads(message_str)
                    msg_type = message_dict.get("type")
                    token_mint = message_dict.get("token_mint")
                    if not token_mint:
                        continue

                    if msg_type == "new_token":
                        symbol = message_dict.get("symbol", token_mint[:6])
                        start_time_dt = parse_datetime_from_string(
                            message_dict.get("start_time_utc")
                        ) or datetime.now(timezone.utc)
                        active_listener_internal_tokens[token_mint] = {
                            "symbol": symbol,
                            "start_time": start_time_dt,
                        }
                        if token_mint not in token_price_history:
                            token_price_history[token_mint] = pd.DataFrame()

                        chain_id_from_msg = message_dict.get(
                            "chain_id", DEXSCREENER_CHAIN_ID_DEFAULT
                        )
                        dex_info = token_dexscreener_status.get(token_mint)
                        if not dex_info or (
                            dex_info.get("status") not in ["approved", "pending"]
                            and (
                                not dex_info.get("fetch_task")
                                or dex_info.get("fetch_task").done()
                            )
                        ):
                            if DEBUG_MODE:
                                print(
                                    f"[SYSTEM] Creating DexScreener task for new token: {symbol} ({token_mint[:6]})"
                                )
                            asyncio.create_task(
                                check_dexscreener_status(token_mint, chain_id_from_msg)
                            )

                        if "current_usd_price_ws" in message_dict:
                            await process_token_update(token_mint, symbol, message_dict)

                    elif msg_type == "remove_token":
                        removed_token_info = active_listener_internal_tokens.pop(
                            token_mint, None
                        )
                        symbol_removed = (
                            removed_token_info["symbol"]
                            if removed_token_info
                            else token_mint[:6]
                        )

                        if token_mint in token_dexscreener_status:
                            task_to_cancel = token_dexscreener_status[token_mint].get(
                                "fetch_task"
                            )
                            if task_to_cancel and not task_to_cancel.done():
                                task_to_cancel.cancel()
                                if DEBUG_MODE:
                                    print(
                                        f"[DEXSCREENER] Cancelled DexScreener task for removed token: {symbol_removed} ({token_mint[:6]})"
                                    )
                            del token_dexscreener_status[token_mint]

                        if token_mint in active_signals_sent:
                            for strat_name_live in list(
                                active_signals_sent[token_mint].keys()
                            ):
                                active_sig_data = active_signals_sent[token_mint][
                                    strat_name_live
                                ]
                                last_price_series = token_price_history.get(
                                    token_mint, pd.DataFrame()
                                )
                                last_price = np.nan
                                if (
                                    not last_price_series.empty
                                    and "current_usd_price_ws"
                                    in last_price_series.columns
                                    and not last_price_series["current_usd_price_ws"]
                                    .dropna()
                                    .empty
                                ):
                                    last_price = (
                                        last_price_series["current_usd_price_ws"]
                                        .dropna()
                                        .iloc[-1]
                                    )

                                sell_price_force = message_dict.get(
                                    "current_usd_price_ws", last_price
                                )
                                if pd.notna(sell_price_force):
                                    strat_conf = strategy_params_map.get(
                                        strat_name_live, {}
                                    )
                                    base_t = strat_conf.get(
                                        "base_strategy_type", "Unknown_ForceSell"
                                    )
                                    force_sell_instr = {
                                        "type": "SELL_INSTRUCTION",
                                        "instruction_id": f"FSELL_{strat_name_live.replace(' ', '_')[:15]}_{token_mint[:6]}_{int(time.time())}",
                                        "strategy_name": strat_name_live,
                                        "base_strategy_type": base_t,
                                        "token_mint": token_mint,
                                        "token_symbol": symbol_removed,
                                        "sell_price_target": float(sell_price_force),
                                        "reason": "TOKEN_REMOVED_FS",
                                        "original_buy_price_at_signal": active_sig_data.get(
                                            "buy_price"
                                        ),
                                        "original_investment_usd": active_sig_data.get(
                                            "investment_usd_at_buy"
                                        ),
                                        "timestamp_utc": datetime.now(
                                            timezone.utc
                                        ).isoformat(),
                                        "details": {
                                            "message": "Token removed from data source"
                                        },
                                    }
                                    if await send_instruction_to_sniper(
                                        force_sell_instr
                                    ):
                                        del active_signals_sent[token_mint][
                                            strat_name_live
                                        ]
                                        log_entry = {
                                            k: force_sell_instr[k]
                                            for k in [
                                                "instruction_id",
                                                "strategy_name",
                                                "base_strategy_type",
                                                "token_mint",
                                                "token_symbol",
                                                "timestamp_utc",
                                            ]
                                        }
                                        log_entry.update(
                                            {
                                                "instruction_type": "FORCE_SELL",
                                                "price_at_signal": sell_price_force,
                                                "details": json.dumps(
                                                    force_sell_instr["details"],
                                                    default=str,
                                                ),
                                                "investment_usd_at_buy": active_sig_data.get(
                                                    "investment_usd_at_buy"
                                                ),
                                            }
                                        )
                                        sent_instructions_log_df = pd.concat(
                                            [
                                                sent_instructions_log_df,
                                                pd.DataFrame([log_entry]),
                                            ],
                                            ignore_index=True,
                                        )

                            if (
                                token_mint in active_signals_sent
                                and not active_signals_sent[token_mint]
                            ):
                                del active_signals_sent[token_mint]
                            save_simulation_state()
                            try:
                                sent_instructions_log_df.to_csv(
                                    SENT_INSTRUCTIONS_LOG_FILE, index=False
                                )
                            except Exception as e:
                                print(f"[LOG_ERROR] CSV (force_sell): {e}")

                        if token_mint in token_price_history:
                            del token_price_history[token_mint]
                        print(
                            f"[DATA_SERVER] Token {symbol_removed} ({token_mint[:6]}) removed from active monitoring."
                        )

                    elif msg_type == "token_update":
                        symbol_to_use = token_mint[:6]
                        should_process_update = False
                        ensure_tracking_for_update = False

                        if token_mint in active_listener_internal_tokens:
                            symbol_to_use = active_listener_internal_tokens[token_mint][
                                "symbol"
                            ]
                            should_process_update = True
                        elif token_mint in active_signals_sent:
                            sym_temp = token_mint[:6]  # Default
                            # Attempt to find a more descriptive symbol from existing active signals
                            if token_mint in active_signals_sent:
                                for strat_data_dict in active_signals_sent[
                                    token_mint
                                ].values():
                                    if (
                                        "token_symbol" in strat_data_dict
                                        and strat_data_dict["token_symbol"]
                                    ):
                                        sym_temp = strat_data_dict["token_symbol"]
                                        break  # Found one, use it

                            active_listener_internal_tokens[token_mint] = {
                                "symbol": sym_temp,
                                "start_time": datetime.now(timezone.utc),
                            }
                            symbol_to_use = active_listener_internal_tokens[token_mint][
                                "symbol"
                            ]
                            if token_mint not in token_price_history:
                                token_price_history[token_mint] = pd.DataFrame()
                            should_process_update = True
                        else:
                            if DEBUG_MODE:
                                print(
                                    f"[DATA_SERVER] Token {token_mint[:6]} (update for untracked). Initializing tracking."
                                )
                            active_listener_internal_tokens[token_mint] = {
                                "symbol": token_mint[:6],
                                "start_time": datetime.now(timezone.utc),
                            }
                            symbol_to_use = token_mint[:6]
                            if token_mint not in token_price_history:
                                token_price_history[token_mint] = pd.DataFrame()
                            should_process_update = True
                            ensure_tracking_for_update = True

                        if ensure_tracking_for_update:
                            chain_id_from_msg = message_dict.get(
                                "chain_id", DEXSCREENER_CHAIN_ID_DEFAULT
                            )
                            dex_info = token_dexscreener_status.get(token_mint)
                            if not dex_info or (
                                dex_info.get("status") not in ["approved", "pending"]
                                and (
                                    not dex_info.get("fetch_task")
                                    or dex_info.get("fetch_task").done()
                                )
                            ):
                                if DEBUG_MODE:
                                    print(
                                        f"[SYSTEM] Creating DexScreener task for token {symbol_to_use} ({token_mint[:6]}) from token_update."
                                    )
                                asyncio.create_task(
                                    check_dexscreener_status(
                                        token_mint, chain_id_from_msg
                                    )
                                )

                        if should_process_update:
                            await process_token_update(
                                token_mint, symbol_to_use, message_dict
                            )

                except json.JSONDecodeError:
                    print(f"[DATA_SERVER] Invalid JSON: {message_str[:100]}...")
                except Exception as e:
                    err_token_info = token_mint[:6] if token_mint else "UnknownToken"
                    print(
                        f"[DATA_SERVER] Error processing message for {err_token_info}: {e}"
                    )
                    if DEBUG_MODE:
                        traceback.print_exc()

        except (ConnectionResetError, asyncio.IncompleteReadError):
            print("[DATA_SERVER] Connection to server reset/lost.")
            break

        except asyncio.CancelledError:
            print("[DATA_SERVER] Listener task cancelled.")
            raise

        except Exception as e:
            print(f"[DATA_SERVER] Unknown error in read loop: {e}")
            if DEBUG_MODE:
                traceback.print_exc()
            break

        except (ConnectionRefusedError, OSError) as e:
            print(f"[DATA_SERVER] Connection refused/OS error: {e}. Retrying in 5s...")
        except Exception as e:
            print(f"[DATA_SERVER] Unexpected error in outer connection loop: {e}")
            if DEBUG_MODE:
                traceback.print_exc()
        finally:  # Corrected block
            if ds_writer and not ds_writer.is_closing():
                try:
                    ds_writer.close()
                    await ds_writer.wait_closed()
                except Exception as e_close_ds:
                    if DEBUG_MODE:
                        print(f"[DEBUG_CLOSE] Error closing ds_writer: {e_close_ds}")
                    pass
            if reader and hasattr(reader, "feed_eof"):
                try:
                    reader.feed_eof()
                except Exception as e_eof_reader:
                    if DEBUG_MODE:
                        print(f"[DEBUG_CLOSE] Error on reader.feed_eof: {e_eof_reader}")
                    pass

        print("[DATA_SERVER] Disconnected. Attempting to reconnect in 5 seconds...")
        await asyncio.sleep(5)


async def main_listener_entry_point():
    print("[MAIN] Starting listener application...")
    sniper_task = asyncio.create_task(connect_to_sniper_bot())
    data_task = asyncio.create_task(connect_to_data_server())
    try:
        await asyncio.gather(sniper_task, data_task)
    except asyncio.CancelledError:
        print("[MAIN] Main listener tasks cancelled.")
    finally:
        print("[MAIN] Main listener shutting down. Performing final state save.")
        save_simulation_state()
        global sniper_writer
        if sniper_writer and not sniper_writer.is_closing():
            sniper_writer.close()
            try:
                await sniper_writer.wait_closed()
            except Exception as e_close_sniper:
                if DEBUG_MODE:
                    print(
                        f"[DEBUG_CLOSE] Error closing sniper_writer: {e_close_sniper}"
                    )
                pass  # Ignore errors on close

        print("[MAIN] Cancelling outstanding DexScreener tasks...")
        for tmint, status_info in list(token_dexscreener_status.items()):
            task = status_info.get("fetch_task")
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    if DEBUG_MODE:
                        print(
                            f"[DEXSCREENER] Task for {tmint} confirmed cancelled on shutdown."
                        )
                except Exception as e:
                    if DEBUG_MODE:
                        print(
                            f"[DEXSCREENER] Error awaiting cancelled task for {tmint}: {e}"
                        )
        print("[MAIN] Listener exited.")


if __name__ == "__main__":
    try:
        asyncio.run(main_listener_entry_point())
    except KeyboardInterrupt:
        print("\n[MAIN_LOOP] Listener stopped by user (KeyboardInterrupt).")
    except Exception as e:
        print(f"\n[MAIN_LOOP] An unhandled error occurred in main: {e}")
        traceback.print_exc()
    finally:
        print("[MAIN_LOOP] Application cleanup: ensuring final state save.")
        save_simulation_state()
        print("[MAIN_LOOP] Application cleanup finished.")
