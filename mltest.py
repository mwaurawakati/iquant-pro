# ---- ml_discovery.py ----
import json
import multiprocessing
import os
import random
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone

import joblib  # For saving/loading sklearn models/scalers
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb  # For XGBoost
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# --- Streamlit Page Configuration ---
st.set_page_config(layout="wide", page_title="ML Strategy Discovery Engine")

# --- Configuration ---
DEBUG_MODE = False
# RECENT_TOKENS_TO_BACKTEST_COUNT is less directly applicable here,
# as we typically use all available historical data for training/testing.
# However, we might use a subset for faster iteration during development.
ML_DATA_SAMPLE_SIZE = (
    2000  # Number of tokens to sample for ML data generation (if not using all)
)
ML_MODEL_DIR = "ml_models"  # Directory to save trained models
os.makedirs(ML_MODEL_DIR, exist_ok=True)


# Determine number of worker processes (can be used for parallel feature engineering if complex)
try:
    WORKER_PROCESSES = max(
        1, multiprocessing.cpu_count() - 2
    )  # Leave 2 for main app and OS
except NotImplementedError:
    WORKER_PROCESSES = 2
st.sidebar.caption(
    f"Using up to {WORKER_PROCESSES} parallel workers for data prep (if implemented)."
)


# --- Global Default Configurations for Sidebar ---
_DEFAULT_LOCAL_DATA_PATH_ML = (
    "/Users/tryt0n/Documents/ML-bot/logdata13maynew.csv"  # Replace
)
_DEFAULT_FEATURE_LOOKBACK_WINDOW_ML = (
    15  # Minutes: How far back to look for feature calculation at each point
)
_DEFAULT_TARGET_HORIZON_ML = (
    60  # Minutes: How far ahead to look to define if a buy was profitable
)
_DEFAULT_TARGET_TP_PCT_ML = 0.20  # 20% TP for labeling
_DEFAULT_TARGET_SL_PCT_ML = 0.10  # 10% SL for labeling
_DEFAULT_ML_TEST_SIZE = 0.25
_DEFAULT_XGB_N_ESTIMATORS = 100
_DEFAULT_XGB_MAX_DEPTH = 5
_DEFAULT_PREDICTION_THRESHOLD = 0.6  # Probability threshold for classifying a buy

# --- Feature Names (from your original script, select relevant ones for ML) ---
ALL_FEATURE_NAMES_FROM_LOG = [  # Copied from your strategy_discovery.py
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
# Select a subset of features for the ML model (can be made configurable)
DEFAULT_ML_FEATURES = [
    "price_velocity_30s_pct",
    "dexs_volume_m5",
    "dexs_txns_m5_buys",
    "dexs_txns_m5_sells",
    "ta_rsi_14_5m",
    "calculated_mcap_ws",
    "percent_held_by_top_10_excl_lp",
    # Add more features you deem important
]

# --- SIDEBAR CONTROLS for ML ---
st.sidebar.title("ML Discovery Controls")
data_path_ml_config = st.sidebar.text_input(
    "Historical Data CSV Path", _DEFAULT_LOCAL_DATA_PATH_ML, key="ml_data_path"
)
# Feature Engineering Params
st.sidebar.subheader("Feature Engineering & Target Definition")
selected_ml_features = st.sidebar.multiselect(
    "Select Features for Model",
    options=ALL_FEATURE_NAMES_FROM_LOG,
    default=DEFAULT_ML_FEATURES,
    key="ml_features_select",
)
# feature_lookback_ml_config = st.sidebar.number_input(
# "Feature Lookback Window (min)", 1, 120, _DEFAULT_FEATURE_LOOKBACK_WINDOW_ML, 1, key="ml_feature_lookback"
# ) # This might be complex if features are already pre-calculated with fixed windows (like _m5, _h1)
# For now, assume features are as-is from the log at each timestamp. More advanced feature engineering can be added.

target_horizon_ml_config = st.sidebar.number_input(
    "Target Definition: Future Horizon (min)",
    5,
    240,
    _DEFAULT_TARGET_HORIZON_ML,
    5,
    key="ml_target_horizon",
)
target_tp_pct_ml_config = st.sidebar.number_input(
    "Target Definition: Take Profit %",
    0.01,
    5.0,
    _DEFAULT_TARGET_TP_PCT_ML,
    0.01,
    format="%.2f",
    key="ml_target_tp",
)
target_sl_pct_ml_config = st.sidebar.number_input(
    "Target Definition: Stop Loss %",
    0.01,
    0.9,
    _DEFAULT_TARGET_SL_PCT_ML,
    0.01,
    format="%.2f",
    key="ml_target_sl",
)

# Model Training Params
st.sidebar.subheader("Model Training")
ml_model_type_config = st.sidebar.selectbox(
    "Select Model Type",
    ["XGBoostClassifier"],
    key="ml_model_type",  # Add more later e.g. RandomForest
)
ml_test_size_config = st.sidebar.slider(
    "Train/Test Split (Test Size)",
    0.1,
    0.5,
    _DEFAULT_ML_TEST_SIZE,
    0.05,
    key="ml_test_split",
)
prediction_threshold_config = st.sidebar.slider(
    "Prediction Threshold (Prob > this = Buy)",
    0.5,
    0.95,
    _DEFAULT_PREDICTION_THRESHOLD,
    0.01,
    key="ml_pred_thresh",
)

if ml_model_type_config == "XGBoostClassifier":
    xgb_n_estimators_config = st.sidebar.number_input(
        "XGB: N Estimators", 50, 1000, _DEFAULT_XGB_N_ESTIMATORS, 50, key="ml_xgb_n_est"
    )
    xgb_max_depth_config = st.sidebar.number_input(
        "XGB: Max Depth", 2, 20, _DEFAULT_XGB_MAX_DEPTH, 1, key="ml_xgb_max_depth"
    )
    xgb_learning_rate_config = st.sidebar.slider(
        "XGB: Learning Rate", 0.01, 0.3, 0.1, 0.01, key="ml_xgb_lr"
    )


# Backtesting Params for ML model (these are for executing the ML strategy)
st.sidebar.subheader("ML Strategy Backtest Execution Params")
ml_bt_hold_sec_config = st.sidebar.number_input(
    "Hold Seconds", 60, 3600, 600, 60, key="ml_bt_hold"
)
ml_bt_tp_config = st.sidebar.number_input(
    "Take Profit %", 0.01, 5.0, 0.20, 0.01, format="%.2f", key="ml_bt_tp"
)
ml_bt_sl_config = st.sidebar.number_input(
    "Stop Loss %", 0.01, 0.9, 0.10, 0.01, format="%.2f", key="ml_bt_sl"
)
ml_bt_trailing_sl_config = st.sidebar.selectbox(
    "Trailing SL %", [None, 0.05, 0.10, 0.15], index=0, key="ml_bt_tsl"
)
ml_bt_investment_config = st.sidebar.number_input(
    "Investment per Trade ($)", 10.0, 1000.0, 100.0, 10.0, key="ml_bt_inv"
)


# --- Need to copy calculate_strategy_metrics from the other script ---
def calculate_strategy_metrics(trades_df_input):  # Copied from strategy_discovery.py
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
    max_consecutive_losses_val = calculate_max_consecutive_losses(
        trades_df_input
    )  # Assuming this function is also copied/available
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


# --- DATETIME & DATA LOADING HELPERS (can reuse from strategy_discovery.py) ---
def parse_iso_to_datetime(iso_str):  # Copied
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


@st.cache_data
def load_ml_data(_file_path_cache_ml, _selected_features_ml):  # Adapted for ML features
    try:
        if _file_path_cache_ml.endswith(".csv"):
            df = pd.read_csv(_file_path_cache_ml, dtype=str, low_memory=False)
        elif _file_path_cache_ml.endswith(".xlsx"):
            df = pd.read_excel(_file_path_cache_ml, dtype=str)
        else:
            st.error(f"Unsupported file format: {_file_path_cache_ml}")
            return pd.DataFrame()

        required_cols = [
            "report_timestamp_utc",
            "token_mint",
            "current_usd_price_ws",
        ] + list(_selected_features_ml)
        present_cols = [col for col in required_cols if col in df.columns]
        missing_cols = list(set(required_cols) - set(present_cols))
        if missing_cols and not all(
            col.startswith("min_") or col.startswith("max_") for col in missing_cols
        ):  # Allow min/max to be missing if not used
            # Check if missing cols are actually in the _selected_features_ml, not just the base required
            truly_missing_features = [
                mf for mf in _selected_features_ml if mf not in df.columns
            ]
            if truly_missing_features:
                st.error(f"Data missing selected ML features: {truly_missing_features}")
                return pd.DataFrame()

        df["report_timestamp_utc"] = pd.to_datetime(
            df["report_timestamp_utc"], errors="coerce", utc=True
        )
        df = df.dropna(
            subset=["report_timestamp_utc", "token_mint", "current_usd_price_ws"]
        )
        if df.empty:
            st.warning(
                "No valid base data (timestamp, mint, price) after initial cleaning."
            )
            return pd.DataFrame()

        # Convert only selected features and price to numeric
        cols_to_convert_ml = list(set(_selected_features_ml + ["current_usd_price_ws"]))
        for col in cols_to_convert_ml:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            # else: # If a selected feature is missing after all, it will become NaN later or cause error
            #    df[col] = np.nan # Add it as NaN if absolutely necessary for schema, but error above is better

        # Drop rows where essential price is NaN, but allow NaNs in features for now (handle in imputation)
        df = df.dropna(subset=["current_usd_price_ws"])
        if df.empty:
            st.warning("No valid prices after conversion for ML data.")
            return pd.DataFrame()

        # Keep only selected features + necessary columns for labeling/backtesting
        df = df.set_index("report_timestamp_utc").sort_index()
        # Ensure all selected_ml_features are present, if not they will be NaN
        final_cols_to_keep = list(
            set(["token_mint", "current_usd_price_ws"] + _selected_features_ml)
        )
        df_final = df[[col for col in final_cols_to_keep if col in df.columns]].copy()

        return df_final
    except FileNotFoundError:
        st.error(f"Data file not found: {_file_path_cache_ml}")
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Error loading ML data: {e}")
        traceback.print_exc()
        return pd.DataFrame()


# --- ML DATA PREPARATION ---
def create_labels(df_token, target_tp, target_sl, horizon_minutes):
    """
    For a given token's DataFrame, create target labels.
    Label 1 (Buy) if TP is hit before SL within horizon_minutes.
    Label 0 (Hold/Sell) otherwise.
    """
    labels = pd.Series(index=df_token.index, dtype=int, data=0)
    price_col = "current_usd_price_ws"

    for current_time, row in df_token.iterrows():
        current_price = row[price_col]
        if pd.isna(current_price):
            continue

        tp_price_target = current_price * (1 + target_tp)
        sl_price_target = current_price * (1 - target_sl)
        horizon_end_time = current_time + timedelta(minutes=horizon_minutes)

        future_data = df_token.loc[
            (df_token.index > current_time) & (df_token.index <= horizon_end_time)
        ]

        if future_data.empty:
            continue  # Not enough data to determine outcome

        outcome_found = False
        for _, future_row in future_data.iterrows():
            future_price = future_row[price_col]
            if pd.isna(future_price):
                continue

            if future_price >= tp_price_target:
                labels.loc[current_time] = 1  # Profitable buy
                outcome_found = True
                break
            if future_price <= sl_price_target:
                labels.loc[current_time] = 0  # Loss, not a buy signal
                outcome_found = True
                break
        # If neither TP nor SL hit within horizon, it's a 0 (not a buy signal based on this rule)
    return labels


def prepare_ml_dataset(
    full_df, selected_features, target_tp, target_sl, horizon_minutes, status_area
):
    """Prepares the full dataset for ML model training."""
    if full_df.empty or not selected_features:
        st.warning("ML Data or selected features are empty. Cannot prepare dataset.")
        return pd.DataFrame(), pd.Series(dtype=int)

    all_features_list = []
    all_labels_list = []
    processed_tokens = 0
    unique_tokens = full_df["token_mint"].unique()

    # Consider sampling for faster initial runs during development
    # if len(unique_tokens) > ML_DATA_SAMPLE_SIZE:
    #     status_area.text(f"Sampling {ML_DATA_SAMPLE_SIZE} tokens for ML data prep...")
    #     unique_tokens = random.sample(list(unique_tokens), ML_DATA_SAMPLE_SIZE)

    for token_mint in unique_tokens:
        df_token = full_df[full_df["token_mint"] == token_mint].copy()
        if (
            df_token.empty or len(df_token) < 2
        ):  # Need at least 2 points for future lookup
            continue

        # Create labels for this token
        token_labels = create_labels(df_token, target_tp, target_sl, horizon_minutes)

        # Align features (from df_token) with labels. Features are taken at the time of the label.
        # Ensure all selected_features exist in df_token
        token_features_df = df_token[selected_features].copy()

        # Drop rows where labels could not be determined (e.g. end of dataset for a token)
        # or where features might be NaN (handle imputation later, or drop here)
        valid_indices = token_labels.index.intersection(token_features_df.index)

        token_features_df = token_features_df.loc[valid_indices]
        token_labels = token_labels.loc[valid_indices]

        # Impute NaNs in features (simple mean imputation for now)
        # More sophisticated imputation can be added (median, KNNImputer, etc.)
        for col in token_features_df.columns:
            if token_features_df[col].isnull().any():
                token_features_df[col] = token_features_df[col].fillna(
                    token_features_df[col].median()
                )  # Use median for robustness

        # Drop any rows that are still all NaN after imputation (should be rare if price is present)
        token_features_df.dropna(how="all", inplace=True)
        token_labels = token_labels.loc[token_features_df.index]  # Re-align labels

        if not token_features_df.empty:
            all_features_list.append(token_features_df)
            all_labels_list.append(token_labels)

        processed_tokens += 1
        if processed_tokens % 50 == 0:  # Update status periodically
            status_area.text(
                f"Prepared ML data for {processed_tokens}/{len(unique_tokens)} tokens..."
            )

    if not all_features_list:
        st.warning("No feature data generated after processing tokens.")
        return pd.DataFrame(), pd.Series(dtype=int)

    X_final = pd.concat(all_features_list)
    y_final = pd.concat(all_labels_list)

    # Final check for NaNs that might have slipped through or been created by concat
    X_final.fillna(
        0, inplace=True
    )  # Fallback imputation, or re-evaluate median globally

    status_area.text(
        f"ML Dataset prepared: {len(X_final)} samples. Class distribution:\n{y_final.value_counts(normalize=True)}"
    )
    return X_final, y_final


# --- ML Model Training & Backtesting ---
def train_ml_model(X_train, y_train, model_type, xgb_params=None):
    """Trains the specified ML model."""
    if model_type == "XGBoostClassifier":
        model = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",  # or 'auc'
            use_label_encoder=False,  # Recommended for modern XGBoost
            n_estimators=xgb_params.get("n_estimators", 100),
            max_depth=xgb_params.get("max_depth", 3),
            learning_rate=xgb_params.get("learning_rate", 0.1),
            random_state=42,
            # scale_pos_weight can be useful for imbalanced datasets
            # scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum() if (y_train == 1).sum() > 0 else 1
        )
        model.fit(X_train, y_train)
        return model
    # Add other model types here (RandomForest, etc.)
    else:
        st.error(f"Unsupported model type: {model_type}")
        return None


def backtest_ml_strategy(
    all_price_data_df,
    ml_model,
    scaler,
    selected_features,
    pred_threshold,
    hold_sec,
    tp_pct,
    sl_pct,
    trailing_sl_pct,
    investment_usd,
    status_area_bt,
):
    """
    Backtests a trained ML model as a trading strategy.
    """
    completed_trades = []
    # Ensure we use only the selected features for prediction that the model was trained on
    if not all(feat in all_price_data_df.columns for feat in selected_features):
        missing_feats_bt = [
            feat for feat in selected_features if feat not in all_price_data_df.columns
        ]
        status_area_bt.error(
            f"Backtesting Error: ML model features missing from data: {missing_feats_bt}"
        )
        return []

    unique_tokens_bt = all_price_data_df["token_mint"].unique()
    # Consider sampling for faster backtesting during dev
    # if len(unique_tokens_bt) > ML_DATA_SAMPLE_SIZE // 2: # Sample fewer for backtest
    #     unique_tokens_bt = random.sample(list(unique_tokens_bt), ML_DATA_SAMPLE_SIZE // 2)

    tokens_processed_bt = 0
    for token_mint in unique_tokens_bt:
        token_data = all_price_data_df[
            all_price_data_df["token_mint"] == token_mint
        ].copy()
        if token_data.empty or len(token_data) < 2:
            continue

        token_data_features = token_data[selected_features].copy()
        # Impute and scale features just like during training
        for col in token_data_features.columns:  # Impute before scaling
            if token_data_features[col].isnull().any():
                # IMPORTANT: Use statistics from the TRAINING set for imputation if possible,
                # or a robust method like median from the current token's history up to that point.
                # For simplicity here, using median of the column from this token's current data.
                # This introduces some lookahead bias for imputation.
                # A better way is to save training set medians or use a pipeline.
                token_data_features[col] = token_data_features[col].fillna(
                    token_data_features[col].median()
                )
        token_data_features.fillna(
            0, inplace=True
        )  # Final fallback for any remaining NaNs

        if scaler:  # Apply scaling if a scaler was used during training
            try:
                scaled_features = scaler.transform(token_data_features)
                # XGBoost can sometimes handle unscaled data well, but good practice for many models.
                # If using a model sensitive to feature scaling, ensure this is done.
                # For this example, we'll predict on the DataFrame directly if XGBoost.
                # If your XGBoost was trained on scaled data, you MUST scale here.
                # Assuming for now XGBoost was trained on unscaled (or scaled, and scaler is passed).
                # If you scaled X_train for XGBoost, use scaled_features for prediction.
                # For now, let's assume you might have scaled, so we pass it.
                # If not, the scaler.transform would be the identity or throw an error if scaler is None.
                # It's often better to train XGBoost on unscaled data unless features have vastly different ranges.
                # For this example, let's assume features_for_pred can be token_data_features if scaler is None.
                features_for_pred = (
                    pd.DataFrame(
                        scaled_features,
                        columns=selected_features,
                        index=token_data_features.index,
                    )
                    if scaler
                    else token_data_features
                )
            except Exception as e_scale_bt:
                status_area_bt.warning(
                    f"Error scaling features for {token_mint} during backtest: {e_scale_bt}. Skipping token."
                )
                continue

        else:  # No scaler provided
            features_for_pred = token_data_features

        try:
            # Get probabilities for the positive class (buy)
            buy_probabilities = ml_model.predict_proba(features_for_pred)[:, 1]
        except Exception as e_pred_bt:
            status_area_bt.warning(
                f"Error predicting for {token_mint} during backtest: {e_pred_bt}. Skipping token."
            )
            continue

        active_trade = None
        for current_time, row in token_data.iterrows():
            current_price = row["current_usd_price_ws"]
            if pd.isna(current_price):
                continue

            idx_loc = features_for_pred.index.get_loc(
                current_time, method="nearest"
            )  # find closest index
            current_buy_prob = buy_probabilities[idx_loc]

            # Sell Logic (if a trade is active)
            if active_trade:
                # Update TSL for active trade
                if (
                    active_trade["trailing_sl_pct"]
                    and current_price > active_trade["highest_price_since_buy"]
                ):
                    active_trade["highest_price_since_buy"] = current_price
                    active_trade["current_tsl_price"] = current_price * (
                        1 - active_trade["trailing_sl_pct"]
                    )
                    if (
                        active_trade["sl_price"] > 1e-9
                    ):  # Ensure TSL isn't below hard SL
                        active_trade["current_tsl_price"] = max(
                            active_trade["current_tsl_price"], active_trade["sl_price"]
                        )

                exit_reason_bt = None
                if current_price >= active_trade["tp_price"]:
                    exit_reason_bt = "TP"
                elif current_price <= active_trade["sl_price"]:
                    exit_reason_bt = "SL"
                elif (
                    active_trade["trailing_sl_pct"]
                    and active_trade["current_tsl_price"] > 1e-9
                    and current_price <= active_trade["current_tsl_price"]
                ):
                    exit_reason_bt = "TrailingSL"
                elif current_time >= active_trade["max_hold_time_dt"]:
                    exit_reason_bt = "TimeExit"

                if exit_reason_bt:
                    sell_price_bt = current_price
                    pnl_pct = (
                        sell_price_bt - active_trade["buy_price"]
                    ) / active_trade["buy_price"]
                    pnl_usd = pnl_pct * active_trade["investment_usd"]
                    completed_trades.append(
                        {
                            "trade_id": f"ML_{token_mint[:6]}_{active_trade['buy_time'].timestamp()}",
                            "strategy_name": "ML_Strategy_XGB",  # Generic name
                            "token_symbol": token_mint[:6],
                            "token_address": token_mint,
                            "buy_time": active_trade["buy_time"],
                            "buy_price": active_trade["buy_price"],
                            "sell_time": current_time,
                            "sell_price": sell_price_bt,
                            "exit_reason": exit_reason_bt,
                            "pnl_percentage": pnl_pct,
                            "pnl_usd": pnl_usd,
                            "investment_usd": active_trade["investment_usd"],
                            "base_strategy_type": "ML_XGBoost",
                        }
                    )
                    active_trade = None  # Close trade

            # Buy Logic (if no active trade for this token)
            if not active_trade and current_buy_prob >= pred_threshold:
                buy_price_bt = current_price
                active_trade = {
                    "buy_time": current_time,
                    "buy_price": buy_price_bt,
                    "investment_usd": investment_usd,
                    "tp_price": buy_price_bt * (1 + tp_pct),
                    "sl_price": buy_price_bt * (1 - sl_pct),
                    "trailing_sl_pct": trailing_sl_pct,
                    "highest_price_since_buy": buy_price_bt,
                    "current_tsl_price": (
                        buy_price_bt * (1 - trailing_sl_pct) if trailing_sl_pct else 0
                    ),
                    "max_hold_time_dt": current_time + timedelta(seconds=hold_sec),
                }
                if active_trade["sl_price"] <= 1e-9:
                    active_trade["sl_price"] = buy_price_bt * 0.001  # Safety
                if (
                    active_trade["trailing_sl_pct"] and active_trade["sl_price"] > 1e-9
                ):  # Init TSL correctly
                    active_trade["current_tsl_price"] = max(
                        active_trade["current_tsl_price"], active_trade["sl_price"]
                    )

        tokens_processed_bt += 1
        if tokens_processed_bt % 50 == 0:
            status_area_bt.text(
                f"Backtested ML model on {tokens_processed_bt}/{len(unique_tokens_bt)} tokens..."
            )

    status_area_bt.text(
        f"ML Model Backtest Complete. Trades found: {len(completed_trades)}"
    )
    return completed_trades


# --- Main App Logic for ML Discovery ---
if "ml_discovery_started" not in st.session_state:
    st.session_state.ml_discovery_started = False
if "ml_model_trained" not in st.session_state:
    st.session_state.ml_model_trained = False
if "ml_model" not in st.session_state:
    st.session_state.ml_model = None
if "ml_scaler" not in st.session_state:
    st.session_state.ml_scaler = None  # For feature scaler
if "ml_features_used" not in st.session_state:
    st.session_state.ml_features_used = []
if "ml_X_test" not in st.session_state:
    st.session_state.ml_X_test = pd.DataFrame()
if "ml_y_test" not in st.session_state:
    st.session_state.ml_y_test = pd.Series(dtype=int)
if "ml_backtest_trades_df" not in st.session_state:
    st.session_state.ml_backtest_trades_df = pd.DataFrame()
if "ml_log_messages" not in st.session_state:
    st.session_state.ml_log_messages = []
if "ml_full_data_df" not in st.session_state:
    st.session_state.ml_full_data_df = pd.DataFrame()
if "ml_data_path_last_loaded" not in st.session_state:
    st.session_state.ml_data_path_last_loaded = ""


st.title("🤖 ML Strategy Discovery & Backtesting")
ml_status_placeholder = st.empty()
ml_data_prep_status = st.empty()
ml_training_status = st.empty()
ml_eval_placeholder = st.expander("ML Model Evaluation Metrics", expanded=False)
ml_backtest_status = st.empty()
ml_backtest_plot_placeholder = st.empty()
ml_backtest_summary_placeholder = st.expander(
    "ML Strategy Backtest Summary", expanded=False
)
ml_log_placeholder = st.expander("ML Discovery Log", expanded=False)


if st.sidebar.button("🔬 Prepare Data & Train ML Model", key="ml_train_button"):
    st.session_state.ml_discovery_started = True
    st.session_state.ml_model_trained = False
    st.session_state.ml_model = None
    st.session_state.ml_scaler = None
    st.session_state.ml_features_used = selected_ml_features
    st.session_state.ml_backtest_trades_df = pd.DataFrame()
    st.session_state.ml_log_messages = [
        f"ML process started at {datetime.now(timezone.utc).isoformat()}"
    ]
    ml_status_placeholder.info("Starting ML data preparation and model training...")

    # Load data if not already loaded or path changed
    if (
        st.session_state.ml_full_data_df.empty
        or st.session_state.ml_data_path_last_loaded != data_path_ml_config
    ):
        with st.spinner("Loading historical data for ML..."):
            st.session_state.ml_full_data_df = load_ml_data(
                data_path_ml_config, selected_ml_features
            )
            st.session_state.ml_data_path_last_loaded = data_path_ml_config

    if st.session_state.ml_full_data_df.empty:
        st.error("Failed to load data. Cannot proceed with ML discovery.")
        st.session_state.ml_discovery_started = False
    else:
        st.session_state.ml_log_messages.append("Data loaded successfully.")
        ml_data_prep_status.info(
            "Preparing ML dataset (features & labels)... This can take time."
        )
        try:
            X, y = prepare_ml_dataset(
                st.session_state.ml_full_data_df,
                selected_ml_features,
                target_tp_pct_ml_config,
                target_sl_pct_ml_config,
                target_horizon_ml_config,
                ml_data_prep_status,  # Pass status area for updates
            )
            st.session_state.ml_log_messages.append(
                f"Dataset prepared. X shape: {X.shape}, y shape: {y.shape}"
            )

            if X.empty or y.empty:
                ml_training_status.error(
                    "ML dataset is empty after preparation. Cannot train model."
                )
                st.session_state.ml_log_messages.append(
                    "ML dataset empty. Training stopped."
                )
            else:
                # --- Feature Scaling (Optional but often good) ---
                # Note: XGBoost can be less sensitive to feature scaling than some other models.
                # If you scale, you MUST save the scaler and apply it to new data before prediction.
                # For simplicity, you might start without scaling for XGBoost.
                # If adding, uncomment:
                # ml_training_status.text("Scaling features...")
                # scaler = StandardScaler()
                # X_scaled = scaler.fit_transform(X)
                # st.session_state.ml_scaler = scaler # Save the scaler
                # X_to_split = X_scaled
                X_to_split = X  # If not scaling

                # Split data
                X_train, X_test, y_train, y_test = train_test_split(
                    X_to_split,
                    y,
                    test_size=ml_test_size_config,
                    random_state=42,
                    stratify=y,  # Stratify for imbalanced classes
                )
                st.session_state.ml_X_test = (
                    X_test  # Save for later direct eval if needed
                )
                st.session_state.ml_y_test = y_test
                st.session_state.ml_log_messages.append(
                    f"Data split. Train size: {len(X_train)}, Test size: {len(X_test)}"
                )
                ml_training_status.info(f"Training {ml_model_type_config} model...")

                xgb_params_dict = None
                if ml_model_type_config == "XGBoostClassifier":
                    xgb_params_dict = {
                        "n_estimators": xgb_n_estimators_config,
                        "max_depth": xgb_max_depth_config,
                        "learning_rate": xgb_learning_rate_config,
                    }

                trained_model = train_ml_model(
                    X_train, y_train, ml_model_type_config, xgb_params_dict
                )

                if trained_model:
                    st.session_state.ml_model = trained_model
                    st.session_state.ml_model_trained = True
                    ml_training_status.success(
                        f"{ml_model_type_config} model trained successfully!"
                    )
                    st.session_state.ml_log_messages.append("Model training complete.")

                    # Save the model and scaler
                    model_filename = f"{ML_MODEL_DIR}/ml_model_{ml_model_type_config}_{datetime.now().strftime('%Y%m%d_%H%M')}.joblib"
                    joblib.dump(trained_model, model_filename)
                    st.session_state.ml_log_messages.append(
                        f"Trained model saved to {model_filename}"
                    )
                    if st.session_state.ml_scaler:
                        scaler_filename = f"{ML_MODEL_DIR}/scaler_{datetime.now().strftime('%Y%m%d_%H%M')}.joblib"
                        joblib.dump(st.session_state.ml_scaler, scaler_filename)
                        st.session_state.ml_log_messages.append(
                            f"Scaler saved to {scaler_filename}"
                        )

                else:
                    ml_training_status.error("Model training failed.")
                    st.session_state.ml_log_messages.append("Model training failed.")
        except Exception as e_prep_train:
            ml_training_status.error(
                f"Error during ML data prep/training: {e_prep_train}"
            )
            st.session_state.ml_log_messages.append(
                f"ERROR in prep/train: {traceback.format_exc()}"
            )
            traceback.print_exc()
    st.rerun()


# --- Display ML Model Evaluation and Backtest Results ---
if st.session_state.ml_model_trained and st.session_state.ml_model:
    ml_status_placeholder.success("ML Model is trained. You can evaluate or backtest.")

    with ml_eval_placeholder:
        st.subheader("Model Evaluation on Test Set")
        X_test_eval = st.session_state.ml_X_test
        y_test_eval = st.session_state.ml_y_test

        if (
            not isinstance(X_test_eval, pd.DataFrame)
            or X_test_eval.empty
            or y_test_eval.empty
        ):
            st.warning("Test data not available for evaluation.")
        else:
            try:
                y_pred_proba = st.session_state.ml_model.predict_proba(X_test_eval)[
                    :, 1
                ]
                y_pred_class = (y_pred_proba >= prediction_threshold_config).astype(int)

                st.text(f"Prediction Threshold: {prediction_threshold_config:.2f}")
                st.metric(
                    "Accuracy", f"{accuracy_score(y_test_eval, y_pred_class):.3f}"
                )
                st.metric(
                    "Precision",
                    f"{precision_score(y_test_eval, y_pred_class, zero_division=0):.3f}",
                )
                st.metric(
                    "Recall",
                    f"{recall_score(y_test_eval, y_pred_class, zero_division=0):.3f}",
                )
                st.metric(
                    "F1-Score",
                    f"{f1_score(y_test_eval, y_pred_class, zero_division=0):.3f}",
                )
                st.metric(
                    "ROC AUC Score", f"{roc_auc_score(y_test_eval, y_pred_proba):.3f}"
                )

                st.text("Confusion Matrix:")
                cm = confusion_matrix(y_test_eval, y_pred_class)
                st.dataframe(
                    pd.DataFrame(
                        cm,
                        index=["Actual 0", "Actual 1"],
                        columns=["Predicted 0", "Predicted 1"],
                    )
                )
                st.session_state.ml_log_messages.append(
                    "Model evaluation metrics displayed."
                )

                if ml_model_type_config == "XGBoostClassifier" and hasattr(
                    st.session_state.ml_model, "feature_importances_"
                ):
                    st.subheader("Feature Importances (XGBoost)")
                    importances = st.session_state.ml_model.feature_importances_
                    feature_names = (
                        st.session_state.ml_features_used
                    )  # Should be X_test_eval.columns if X was DF
                    feature_importance_df = pd.DataFrame(
                        {"feature": feature_names, "importance": importances}
                    )
                    feature_importance_df = feature_importance_df.sort_values(
                        by="importance", ascending=False
                    ).head(15)

                    fig_imp, ax_imp = plt.subplots(figsize=(10, 6))
                    ax_imp.barh(
                        feature_importance_df["feature"],
                        feature_importance_df["importance"],
                    )
                    ax_imp.set_xlabel("Importance")
                    ax_imp.set_ylabel("Feature")
                    ax_imp.set_title("Top 15 Feature Importances")
                    plt.gca().invert_yaxis()
                    st.pyplot(fig_imp)
                    plt.close(fig_imp)

            except Exception as e_eval:
                st.error(f"Error during model evaluation: {e_eval}")
                st.session_state.ml_log_messages.append(
                    f"ERROR in evaluation: {traceback.format_exc()}"
                )
                traceback.print_exc()

    if st.button("🚀 Backtest Trained ML Model", key="ml_backtest_button"):
        if st.session_state.ml_full_data_df.empty:
            st.error("Full historical data not loaded. Cannot backtest.")
        else:
            st.session_state.ml_log_messages.append("Starting ML model backtest...")
            ml_backtest_status.info(
                "Running backtest with the trained ML model... This can take time."
            )
            try:
                # Use the full dataset for backtesting the ML model as a strategy
                # The model itself acts as the entry signal generator
                completed_ml_trades = backtest_ml_strategy(
                    st.session_state.ml_full_data_df,  # Use all data for backtesting
                    st.session_state.ml_model,
                    st.session_state.ml_scaler,  # Pass the fitted scaler
                    st.session_state.ml_features_used,  # Features model was trained on
                    prediction_threshold_config,
                    ml_bt_hold_sec_config,
                    ml_bt_tp_config,
                    ml_bt_sl_config,
                    ml_bt_trailing_sl_config,
                    ml_bt_investment_config,
                    ml_backtest_status,  # Pass status area
                )
                st.session_state.ml_backtest_trades_df = pd.DataFrame(
                    completed_ml_trades
                )
                st.session_state.ml_log_messages.append(
                    f"ML backtest complete. Found {len(completed_ml_trades)} trades."
                )
            except Exception as e_bt_ml:
                ml_backtest_status.error(f"Error during ML backtest: {e_bt_ml}")
                st.session_state.ml_log_messages.append(
                    f"ERROR in ML backtest: {traceback.format_exc()}"
                )
                traceback.print_exc()
            st.rerun()  # Rerun to update plots and summary

    if not st.session_state.ml_backtest_trades_df.empty:
        with ml_backtest_plot_placeholder.container():
            st.subheader("ML Strategy Backtest Performance")
            fig_ml_bt, ax_ml_bt = plt.subplots(figsize=(16, 7))
            trades_df_plot_ml = st.session_state.ml_backtest_trades_df.sort_values(
                by="sell_time"
            ).reset_index(drop=True)
            if not trades_df_plot_ml.empty:
                trades_df_plot_ml["cumulative_pnl_usd"] = trades_df_plot_ml[
                    "pnl_usd"
                ].cumsum()
                pnl_ml, trades_ml = trades_df_plot_ml["pnl_usd"].sum(), len(
                    trades_df_plot_ml
                )
                # Ensure sell_time is datetime for plotting
                trades_df_plot_ml["sell_time_dt"] = pd.to_datetime(
                    trades_df_plot_ml["sell_time"], errors="coerce", utc=True
                )

                ax_ml_bt.plot(
                    trades_df_plot_ml["sell_time_dt"],  # Use datetime for x-axis
                    trades_df_plot_ml["cumulative_pnl_usd"],
                    label=f"ML Strategy (PNL:${pnl_ml:,.0f}, Trades:{trades_ml})",
                    marker=".",
                    markersize=3,
                    linewidth=1,
                )
                ax_ml_bt.set_title("ML Strategy Cumulative PNL vs. Time", fontsize=14)
                ax_ml_bt.set_xlabel("Sell Time", fontsize=10)
                ax_ml_bt.set_ylabel("Cumulative PNL (USD)", fontsize=10)
                ax_ml_bt.xaxis.set_major_formatter(
                    mdates.DateFormatter("%y-%m-%d %H:%M")
                )
                plt.setp(ax_ml_bt.get_xticklabels(), rotation=30, ha="right")
                ax_ml_bt.legend(fontsize=9)
                ax_ml_bt.grid(True, linestyle="--", alpha=0.6)
                plt.tight_layout()
                st.pyplot(fig_ml_bt)
                plt.close(fig_ml_bt)

        with ml_backtest_summary_placeholder:
            # Use the same calculate_strategy_metrics function
            # Need to ensure 'calculate_strategy_metrics' is defined in this script
            # For now, let's assume it's copied or imported. If not, this part will error.
            # I will copy it below for completeness.
            ml_bt_metrics = calculate_strategy_metrics(
                st.session_state.ml_backtest_trades_df
            )
            st.json(ml_bt_metrics)  # Display metrics

            # Option to save this ML strategy
            st.subheader("Save ML Strategy Configuration")
            ml_strategy_name = st.text_input(
                "Enter a name for this ML Strategy:",
                f"ML_XGB_{datetime.now().strftime('%Y%m%d_%H%M')}",
            )
            if st.button("💾 Save ML Strategy to File", key="save_ml_strat_btn"):
                if st.session_state.ml_model and ml_strategy_name:
                    model_path_final = f"{ML_MODEL_DIR}/{ml_strategy_name}_model.joblib"
                    scaler_path_final = (
                        f"{ML_MODEL_DIR}/{ml_strategy_name}_scaler.joblib"
                        if st.session_state.ml_scaler
                        else None
                    )

                    joblib.dump(st.session_state.ml_model, model_path_final)
                    if st.session_state.ml_scaler:
                        joblib.dump(st.session_state.ml_scaler, scaler_path_final)

                    ml_strategy_config = {
                        "name_descriptive": ml_strategy_name,
                        "base_strategy_type": f"ML_{ml_model_type_config}",
                        "parameters": {
                            "model_path": model_path_final,
                            "scaler_path": scaler_path_final,
                            "features_used": st.session_state.ml_features_used,
                            "prediction_threshold": prediction_threshold_config,
                            # Execution parameters for the real-time listener
                            "SECONDS_TO_HOLD_BEFORE_SELL": ml_bt_hold_sec_config,
                            "TAKE_PROFIT_PERCENTAGE": ml_bt_tp_config,
                            "STOP_LOSS_PERCENTAGE": ml_bt_sl_config,
                            "TRAILING_STOP_LOSS_PCT": ml_bt_trailing_sl_config,
                            "SIMULATED_INVESTMENT_PER_TRADE_USD": ml_bt_investment_config,
                            "REBALANCE_ENABLED": False,  # ML strategies typically use fixed investment unless specifically designed for rebalancing
                            # Add original XGBoost params for reference if needed
                            "xgb_n_estimators": (
                                xgb_n_estimators_config
                                if ml_model_type_config == "XGBoostClassifier"
                                else None
                            ),
                            "xgb_max_depth": (
                                xgb_max_depth_config
                                if ml_model_type_config == "XGBoostClassifier"
                                else None
                            ),
                            "xgb_learning_rate": (
                                xgb_learning_rate_config
                                if ml_model_type_config == "XGBoostClassifier"
                                else None
                            ),
                        },
                        "performance_metrics": ml_bt_metrics,  # Save backtest metrics
                    }
                    # Save to the main strategies file (or a separate one)
                    # For now, let's print it. You'd append this to your strategies JSON file.
                    st.success(
                        f"ML Strategy '{ml_strategy_name}' configuration prepared and model saved!"
                    )
                    st.json(ml_strategy_config)  # Display the config to be saved
                    st.session_state.ml_log_messages.append(
                        f"ML Strategy config for '{ml_strategy_name}' prepared."
                    )

                    # How to add to existing strategiesfile.json:
                    # strategies_file_path = "/path/to/your/strategiesfile.json" # From your other script
                    # try:
                    #     with open(strategies_file_path, "r+") as f:
                    #         existing_strategies = json.load(f)
                    #         existing_strategies.append(ml_strategy_config)
                    #         f.seek(0)
                    #         json.dump(existing_strategies, f, indent=4)
                    #         f.truncate()
                    #     st.success(f"Appended to {strategies_file_path}")
                    # except Exception as e_save_json:
                    #     st.error(f"Error saving ML strategy to main file: {e_save_json}")
                else:
                    st.warning("Model not trained or name not provided.")


# --- Log Display ---
with ml_log_placeholder:
    st.subheader("ML Discovery Log")
    for msg_ml in reversed(st.session_state.ml_log_messages[-50:]):
        st.text(msg_ml)


def calculate_max_consecutive_losses(trades_df_input):  # Copied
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
