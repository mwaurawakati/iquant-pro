import asyncio
import csv
import json
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import dateutil.parser
import matplotlib.pyplot as plt
import numpy as np
import requests
from matplotlib.ticker import MaxNLocator
from telethon import TelegramClient
from telethon.errors import SessionPasswordNeededError
from telethon.tl.types import PeerChannel

# --- Import API Key from settings.py ---
try:
    from settings import (
        MORALIS_API_KEY,
        TELEGRAM_API_HASH,
        TELEGRAM_API_ID,
        TELEGRAM_SESSION_NAME,
    )
except ImportError:
    print("Error: Could not import API keys or settings from settings.py")
    print("Please create a settings.py file with your API keys:")
    print("MORALIS_API_KEY = 'YOUR_MORALIS_KEY'")
    print("TELEGRAM_API_ID = 12345")
    print("TELEGRAM_API_HASH = 'YOUR_TELEGRAM_HASH'")
    print("TELEGRAM_SESSION_NAME = 'my_telegram_session'")
    sys.exit(1)

# --- Global Configuration ---
OPTIMIZATION_PARAM_RANGES = {
    "tp_levels": {"min": 0.20, "max": 1.50, "step": 0.05},  # Example: 50%, 100%, 150%
    "sl_levels": {"min": 0.30, "max": 0.60, "step": 0.05},  # Example: 20%, 35%, 50%
    "ts_up_activation_levels": {
        "min": 0.30,
        "max": 0.60,
        "step": 0.10,
        "include_none": True,
    },
    "ts_up_trail_percentages": {
        "min": 0.10,
        "max": 0.20,
        "step": 0.10,
        "include_none": True,
    },
    "ts_down_activation_levels": {
        "min": 0.20,
        "max": 0.40,
        "step": 0.10,
        "include_none": True,
    },
    "ts_down_recovery_percentages": {
        "min": 0.10,
        "max": 0.30,
        "step": 0.10,
        "include_none": True,
    },
}
SCALE_OUT_CONFIG = sorted(
    [
        {"level_percent": 0.50, "sell_fraction": 0.30},
        {"level_percent": 1.00, "sell_fraction": 0.50},
        # {"level_percent": 1.80, "sell_fraction": 1.00}, # Example: sell all remaining
    ],
    key=lambda x: x["level_percent"],
)

SIMULATION_TIMEFRAME = "1min"
SIMULATION_WINDOW_MINUTES = 60  # How long to observe after entry for TP/SL/TS/TimeLimit
API_CALL_DELAY = 0.35  # Seconds between Moralis calls during data fetching
INITIAL_PORTFOLIO_BALANCE_USD = 1000.0
TRADE_SIZE_USD = 100.0
APPROX_TOTAL_SUPPLY = 1_000_000_000  # For MC approximation

# Market Cap Filtering for ROUND 1 (Broad)
ROUND1_MIN_MC_USD = 10000  # $10k
ROUND1_MAX_MC_USD = 1000000  # $1M (very broad for Round 1)

# Parameters for ROUND 2 Optimization
TOP_N_STRATEGIES_FOR_ROUND2 = 3
MIN_TRADE_PERCENTAGE_FOR_MC_FILTER = 0.30
MARKET_CAP_BUCKET_INCREMENT_USD = 10000

# For post-simulation analysis (using pre-signal data)
POST_ANALYSIS_THRESHOLDS = {
    "age_minutes": [2, 5, 10, 30, 60],
    "pre_signal_m5_swaps": [0, 5, 10, 20],
    "pre_signal_m5_volume_usd": [5000, 10000, 20000],
}


# --- Helper Function to Generate Parameter Lists ---
def generate_param_list(param_config):
    if not param_config:
        return [None]
    min_val, max_val, step_val = (
        param_config.get("min"),
        param_config.get("max"),
        param_config.get("step"),
    )
    include_none = param_config.get("include_none", False)
    if min_val is None or max_val is None or step_val is None or step_val <= 0:
        return [None] if include_none else [0.20]

    values = [
        round(val, 4) for val in np.arange(min_val, max_val + step_val / 2, step_val)
    ]

    if not values and not include_none:
        return [min_val]

    if include_none:
        if not values:
            return [None]
        if None not in values:
            values.append(None)

    return values if values else ([None] if include_none else [min_val])


# --- Helper Function to Calculate Max Consecutive Losses for JSON ---
def calculate_max_consecutive_losses_for_json(pnl_list):
    if not pnl_list:  # No trades
        return None

    max_l = 0
    current_l = 0
    for pnl in pnl_list:
        if pnl < -1e-9:  # Using a small epsilon for float comparison
            current_l += 1
        else:
            max_l = max(max_l, current_l)
            current_l = 0
    max_l = max(max_l, current_l)  # Check for trailing losses

    return max_l if max_l > 0 else None


# --- Moralis Pair Fetching ---
def fetch_moralis_pumpswap_pair(token_address: str, network: str = "mainnet"):
    url = f"https://solana-gateway.moralis.io/token/{network}/{token_address}/pairs"
    headers = {"Accept": "application/json", "X-API-Key": MORALIS_API_KEY}
    try:
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        data = response.json()
        pumpswap_pairs_info = [
            p
            for p in data.get("pairs", [])
            if p.get("exchangeName") == "PumpSwap"
            and not p.get("inactivePair", False)
            and p.get("pairAddress")
        ]
        if pumpswap_pairs_info:
            pair_info = pumpswap_pairs_info[0]
            pair_addr = pair_info.get("pairAddress")
            token_name = None
            for td in pair_info.get("pair", []):
                if td.get("tokenAddress", "").lower() == token_address.lower():
                    token_name = td.get("tokenName", td.get("tokenSymbol"))
                    break
            if not token_name:
                if (
                    pair_info.get("baseToken", {}).get("address", "").lower()
                    == token_address.lower()
                ):
                    token_name = pair_info.get("baseToken", {}).get(
                        "name", pair_info.get("baseToken", {}).get("symbol")
                    )
                elif (
                    pair_info.get("quoteToken", {}).get("address", "").lower()
                    == token_address.lower()
                ):
                    token_name = pair_info.get("quoteToken", {}).get(
                        "name", pair_info.get("quoteToken", {}).get("symbol")
                    )
            return pair_addr, token_name if token_name else token_address[:6] + "..."
        return None, None
    except:
        return None, None


# --- DexScreener Data Fetching (Token Age) ---
def fetch_dexscreener_creation_time(pair_address: str):
    if not pair_address:
        return None
    url = f"https://api.dexscreener.com/latest/dex/pairs/solana/{pair_address}"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        pair_data = data.get("pair") or (
            data.get("pairs")[0]
            if data.get("pairs") and isinstance(data["pairs"], list) and data["pairs"]
            else None
        )
        if pair_data:
            return pair_data.get("pairCreatedAt")
    except:
        pass
    return None


# --- Fetch Pre-Signal Volume/Swaps from Moralis ---
def fetch_pre_signal_volume_swaps_moralis(
    pair_address: str,
    signal_time_dt: datetime,
    network: str = "mainnet",
    pre_signal_window_minutes: int = 5,
    candle_timeframe: str = "1min",
):
    if not pair_address:
        return {"volume_usd": 0.0, "swaps": 0, "error": "No pair address"}
    base_url = "https://solana-gateway.moralis.io/token"
    currency = "usd"
    headers = {"Accept": "application/json", "X-API-Key": MORALIS_API_KEY}
    endpoint_url_ohlcv = f"{base_url}/{network}/pairs/{pair_address}/ohlcv"
    if signal_time_dt.tzinfo is None:
        signal_time_dt = signal_time_dt.replace(tzinfo=timezone.utc)
    fetch_to_dt = signal_time_dt
    fetch_from_dt = signal_time_dt - timedelta(minutes=pre_signal_window_minutes)
    limit = pre_signal_window_minutes + 5
    if candle_timeframe.endswith("s"):
        try:
            tf_secs = int(candle_timeframe[:-1])
            if tf_secs > 0:
                limit = int((pre_signal_window_minutes * 60) / tf_secs) + 5
        except ValueError:
            pass
    limit = min(max(limit, 5), 100)
    params = {
        "timeframe": candle_timeframe,
        "currency": currency,
        "fromDate": fetch_from_dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "toDate": fetch_to_dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "limit": limit,
    }
    vol = 0.0
    swps = 0
    err = None
    try:
        response = requests.get(
            endpoint_url_ohlcv, headers=headers, params=params, timeout=10
        )
        response.raise_for_status()
        data = response.json().get("result", [])
        if data:
            for candle in data:
                try:
                    candle_ts = dateutil.parser.isoparse(
                        candle.get("timestamp")
                    ).astimezone(timezone.utc)
                    if candle_ts < signal_time_dt:
                        vol += float(candle.get("volume", 0.0) or 0.0)
                        swps += int(candle.get("swaps", 0) or 0)
                except:
                    continue
    except Exception as e:
        err = f"API_ERR_PRE_SIG_VOL: {str(e)[:30]}"
    return {"volume_usd": vol, "swaps": swps, "error": err}


# --- DATA FETCHING Function for a Single Signal ---
def fetch_signal_data_for_backtesting(
    pair_address: str,
    signal_time_dt: datetime,
    network: str = "mainnet",
    timeframe_for_simulation: str = "1min",
    simulation_window_minutes: int = 30,
):
    base_url = "https://solana-gateway.moralis.io/token"
    currency = "usd"
    headers = {"Accept": "application/json", "X-API-Key": MORALIS_API_KEY}
    if signal_time_dt.tzinfo is None:
        signal_time_dt = signal_time_dt.replace(tzinfo=timezone.utc)
    entry_price = None
    actual_entry_time = None
    entry_candle_data_for_sim = None
    entry_start = signal_time_dt
    entry_end = signal_time_dt + timedelta(seconds=10)
    fetch_from = signal_time_dt
    fetch_to = signal_time_dt + timedelta(seconds=60)
    params_entry = {
        "timeframe": "1s",
        "currency": currency,
        "fromDate": fetch_from.strftime("%Y-%m-%dT%H:%M:%S"),
        "toDate": fetch_to.strftime("%Y-%m-%dT%H:%M:%S"),
        "limit": 60,
    }
    ohlcv_url = f"{base_url}/{network}/pairs/{pair_address}/ohlcv"
    try:
        res_entry = requests.get(
            ohlcv_url, headers=headers, params=params_entry, timeout=15
        )
        res_entry.raise_for_status()
        entry_candles = res_entry.json().get("result", [])
        if not entry_candles:
            return {"error": "NO_DATA_FOR_ENTRY_1S"}
        for c in entry_candles:
            ts_s, op_s = c.get("timestamp"), c.get("open")
            if not ts_s or op_s is None:
                continue
            try:
                dt_o = dateutil.parser.isoparse(ts_s)
                c_time = (
                    dt_o.astimezone(timezone.utc)
                    if dt_o.tzinfo
                    else dt_o.replace(tzinfo=timezone.utc)
                )
            except ValueError:
                continue
            if entry_start <= c_time <= entry_end:
                try:
                    entry_price = float(op_s)
                    actual_entry_time = c_time
                    entry_candle_data_for_sim = c
                    break
                except:
                    return {"error": "PRICE_ERROR_1S_ENTRY"}
        if entry_price is None:
            return {"error": "NO_VALID_ENTRY_CANDLE_IN_10S_WINDOW"}
    except requests.exceptions.RequestException as e:
        return {"error": f"API_ERR_ENTRY: {str(e)[:30]}"}
    except Exception as e:
        return {"error": f"UNEX_ERR_ENTRY: {str(e)[:30]}"}

    sim_from = actual_entry_time
    sim_to = actual_entry_time + timedelta(minutes=simulation_window_minutes)
    tf_secs_sim = 0
    if timeframe_for_simulation.endswith("s"):
        try:
            tf_secs_sim = int(timeframe_for_simulation[:-1])
        except:
            pass
    elif timeframe_for_simulation.endswith("m"):
        try:
            tf_secs_sim = int(timeframe_for_simulation[:-1]) * 60
        except:
            pass
    calc_lim_sim = 60
    if tf_secs_sim > 0:
        calc_lim_sim = int((simulation_window_minutes * 60) / tf_secs_sim) + 10
    lim_sim = min(max(calc_lim_sim, 10), 500)
    params_sim = {
        "timeframe": timeframe_for_simulation,
        "currency": currency,
        "fromDate": sim_from.strftime("%Y-%m-%dT%H:%M:%S"),
        "toDate": sim_to.strftime("%Y-%m-%dT%H:%M:%S"),
        "limit": lim_sim,
    }
    try:
        res_sim = requests.get(
            ohlcv_url, headers=headers, params=params_sim, timeout=20
        )
        res_sim.raise_for_status()
        sim_candles_api = res_sim.json().get("result", [])
    except requests.exceptions.RequestException as e:
        return {
            "entry_price": entry_price,
            "actual_entry_time": actual_entry_time,
            "entry_candle_data": entry_candle_data_for_sim,
            "simulation_candles": None,
            "error": f"API_ERR_SIM: {str(e)[:30]}",
        }
    except Exception as e:
        return {
            "entry_price": entry_price,
            "actual_entry_time": actual_entry_time,
            "entry_candle_data": entry_candle_data_for_sim,
            "simulation_candles": None,
            "error": f"UNEX_ERR_SIM: {str(e)[:30]}",
        }
    return {
        "entry_price": entry_price,
        "actual_entry_time": actual_entry_time,
        "entry_candle_data": entry_candle_data_for_sim,
        "simulation_candles": sim_candles_api if sim_candles_api else [],
        "error": None,
    }


# --- SIMULATION Function (with Trailing Stops AND Scale-Outs) ---
def simulate_strategy_on_fetched_data(
    entry_price: float,
    entry_candle_data: dict,
    simulation_candles: list,
    tp_percentage: float,
    sl_percentage: float,
    ts_up_activation_percentage: float | None,
    ts_up_trail_percentage: float | None,
    ts_down_activation_percentage: float | None,
    ts_down_recovery_percentage: float | None,
    scale_out_rules: list,
):
    final_tp_price = round(entry_price * (1 + tp_percentage), 8)
    initial_sl_price = round(entry_price * (1 - sl_percentage), 8)
    pos_frac = 1.0
    weighted_pnl = 0.0
    scale_out_status = {}
    for r in scale_out_rules:
        scale_out_status[r["level_percent"]] = {
            "price": entry_price * (1 + r["level_percent"]),
            "hit": False,
            "sell_fraction": r["sell_fraction"],
        }
    ts_up_active = False
    high_since_entry = entry_price
    current_ts_up_price = None
    ts_dwn_active = False
    low_since_ts_dwn_act = float("inf")
    all_candles = [entry_candle_data] + (
        simulation_candles if simulation_candles else []
    )
    last_candle = entry_candle_data
    exit_log = []
    for candle in all_candles:
        if pos_frac == 0:
            break
        last_candle = candle
        low_s, high_s, close_s = (
            candle.get("low"),
            candle.get("high"),
            candle.get("close"),
        )
        if not all([low_s, high_s, close_s]):
            continue
        try:
            low, high, close_px = float(low_s), float(high_s), float(close_s)
        except:
            continue
        prev_high_since_entry = high_since_entry
        high_since_entry = max(high_since_entry, high)
        if ts_dwn_active:
            low_since_ts_dwn_act = min(low_since_ts_dwn_act, low)
        for lvl_p, lvl_d in sorted(scale_out_status.items()):
            if pos_frac == 0:
                break
            if not lvl_d["hit"] and high >= lvl_d["price"]:
                sell_px = lvl_d["price"]
                sold_frac_orig = pos_frac * lvl_d["sell_fraction"]
                pnl_scale = (sell_px - entry_price) / entry_price
                weighted_pnl += pnl_scale * sold_frac_orig
                exit_log.append(
                    f"Scale@{lvl_p*100:.0f}%({lvl_d['sell_fraction']*100:.0f}%rem)_Px{sell_px:.7f}"
                )
                pos_frac = round(max(0, pos_frac - sold_frac_orig), 8)
                lvl_d["hit"] = True
                if pos_frac == 0:
                    break
        if pos_frac == 0:
            continue
        if ts_up_activation_percentage and ts_up_trail_percentage:
            ts_up_act_px = entry_price * (1 + ts_up_activation_percentage)
            if not ts_up_active and high >= ts_up_act_px:
                ts_up_active = True
                calc_ts = high_since_entry * (1 - ts_up_trail_percentage)
                current_ts_up_price = max(initial_sl_price, calc_ts)
            if ts_up_active and high_since_entry > prev_high_since_entry:
                new_calc_ts = high_since_entry * (1 - ts_up_trail_percentage)
                current_ts_up_price = max(
                    current_ts_up_price or -float("inf"), new_calc_ts
                )
        if ts_down_activation_percentage and ts_down_recovery_percentage:
            ts_dwn_act_px = entry_price * (1 - ts_down_activation_percentage)
            if not ts_dwn_active and low <= ts_dwn_act_px:
                ts_dwn_active = True
                low_since_ts_dwn_act = low
        if high >= final_tp_price:
            weighted_pnl += tp_percentage * pos_frac
            exit_log.append(f"FinalTP_Rem{pos_frac*100:.0f}%")
            return {
                "outcome": "FINAL_TP_HIT",
                "percentage": weighted_pnl,
                "exit_price": final_tp_price,
                "details": ";".join(exit_log),
            }
        if (
            ts_up_active
            and current_ts_up_price is not None
            and low <= current_ts_up_price
        ):
            pnl_tsu = (current_ts_up_price - entry_price) / entry_price
            weighted_pnl += pnl_tsu * pos_frac
            exit_log.append(f"TSUp_Rem{pos_frac*100:.0f}%")
            return {
                "outcome": "TS_UP_HIT_REMAINING",
                "percentage": weighted_pnl,
                "exit_price": current_ts_up_price,
                "details": ";".join(exit_log),
            }
        if ts_dwn_active and ts_down_recovery_percentage:
            ts_dwn_exit_px = low_since_ts_dwn_act * (1 + ts_down_recovery_percentage)
            if high >= ts_dwn_exit_px:
                pnl_tsd = (ts_dwn_exit_px - entry_price) / entry_price
                weighted_pnl += pnl_tsd * pos_frac
                exit_log.append(f"TSDwn_Rem{pos_frac*100:.0f}%")
                return {
                    "outcome": "TS_DOWN_RECOVERY_HIT_REMAINING",
                    "percentage": weighted_pnl,
                    "exit_price": ts_dwn_exit_px,
                    "details": ";".join(exit_log),
                }
        ts_up_protects = (
            ts_up_active
            and current_ts_up_price is not None
            and current_ts_up_price > initial_sl_price
        )
        if low <= initial_sl_price:
            if (
                not ts_up_protects and not ts_dwn_active
            ):  # Only SL if TS Up didn't save or TS Down not active
                weighted_pnl += -sl_percentage * pos_frac
                exit_log.append(f"SL_Rem{pos_frac*100:.0f}%")
                return {
                    "outcome": "INITIAL_SL_HIT_REMAINING",
                    "percentage": weighted_pnl,
                    "exit_price": initial_sl_price,
                    "details": ";".join(exit_log),
                }
            # else if TS up was active and protected, it would have exited above.
            # or if TS down was active, it would wait for recovery or SL

    if pos_frac > 0:  # Position still open at end of simulation window
        last_close_s = last_candle.get("close")
        if last_close_s:
            try:
                last_close = float(last_close_s)
                pnl_tls = (last_close - entry_price) / entry_price
                weighted_pnl += pnl_tls * pos_frac
                exit_log.append(f"TL_Rem{pos_frac*100:.0f}%")
                return {
                    "outcome": "TIME_LIMIT_SELL_REMAINING",
                    "percentage": weighted_pnl,
                    "exit_price": last_close,
                    "details": ";".join(exit_log),
                }
            except:
                exit_log.append(f"TL_ErrPx_Rem{pos_frac*100:.0f}%")
                return {  # Error getting last price, penalize slightly if possible or just log
                    "outcome": "ERROR_LAST_CANDLE_PRICE_TLS_REMAINING",
                    "percentage": weighted_pnl,  # PNL from previous scale-outs if any
                    "exit_price": None,
                    "details": ";".join(exit_log),
                }
        else:  # No last close price available
            exit_log.append(f"TL_NoPx_Rem{pos_frac*100:.0f}%")
            return {
                "outcome": "NO_TARGET_HIT_NO_LAST_CANDLE_TLS_REMAINING",
                "percentage": weighted_pnl,  # PNL from previous scale-outs
                "exit_price": None,
                "details": ";".join(exit_log),
            }

    # All sold via scale-outs before any other exit condition
    if pos_frac == 0:
        return {
            "outcome": "ALL_SOLD_VIA_SCALE_OUTS",  # Changed from "ALL_SOLD_FINAL_CHECK"
            "percentage": weighted_pnl,
            "exit_price": None,  # Exit price is varied across scale-outs
            "details": ";".join(exit_log) if exit_log else "All sold via scale-outs.",
        }

    # Fallback, should ideally not be reached if logic is exhaustive
    return {
        "outcome": "SIM_LOGIC_ERROR_UNHANDLED",
        "percentage": weighted_pnl,  # PNL accumulated so far
        "exit_price": None,
        "details": ";".join(exit_log),
    }


# --- Main Backtesting Orchestrator ---
async def run_strategy_backtester():
    global chan  # Make chan accessible in the JSON saving part if needed
    client = TelegramClient(TELEGRAM_SESSION_NAME, TELEGRAM_API_ID, TELEGRAM_API_HASH)
    print("Connecting to Telegram...")
    try:
        await client.connect()
        if not await client.is_user_authorized():
            print("First run. Please log in.")
            phone = input("Phone: ")
            await client.send_code_request(phone)
            try:
                await client.sign_in(
                    phone,
                    input("Code: "),
                    password=input("2FA Pass (if any, else Enter): ") or None,
                )
            except SessionPasswordNeededError:
                await client.sign_in(password=input("2FA Pass: "))
        print(f"Connected (Session: {TELEGRAM_SESSION_NAME}.session)")
    except Exception as e:
        print(f"TG Connect Error: {e}")
        return

    chan = input("TG Channel username or ID: ").strip()
    if not chan:
        print("Channel empty.")
        await client.disconnect()
        return
    target_signals_str = input(f"Target unique CAs (default 10): ")
    try:
        target_signals_count = int(target_signals_str) if target_signals_str else 10
        if target_signals_count <= 0:
            raise ValueError("Target must be positive.")
    except ValueError as e:
        print(f"Invalid target signals: {e}. Defaulting to 10.")
        target_signals_count = 10
    max_messages_scan = target_signals_count * 25
    print(
        f"Will scan up to {max_messages_scan} messages to find {target_signals_count} unique contract addresses from '{chan}'..."
    )
    raw_sigs_from_tg = []
    unique_cas_found = set()
    regex = re.compile(r"\b([1-9A-HJ-NP-Za-km-z]{30,45}pump)\b", re.I)  # Pump.fun regex
    msgs_scanned = 0
    try:
        entity = (
            PeerChannel(int(chan))
            if chan.lstrip("-").isdigit()
            else await client.get_entity(chan)
        )
        async for msg in client.iter_messages(entity, limit=max_messages_scan):
            msgs_scanned += 1
            if msg.text:
                matches = regex.findall(msg.text)
                new_unique_in_msg = False
                if matches:
                    dt = (
                        msg.date.astimezone(timezone.utc)
                        if msg.date.tzinfo
                        else msg.date.replace(tzinfo=timezone.utc)
                    )
                    for ca_match in matches:
                        ca = ca_match  # directly use the matched CA
                        raw_sigs_from_tg.append(
                            {
                                "contract": ca,
                                "signal_time": dt,
                                "token_name_on_fetch": None,
                                "approximated_mc_at_entry": None,
                                "age_at_call_minutes": None,
                                "pre_signal_m5_swaps": None,
                                "pre_signal_m5_volume_usd": None,
                            }
                        )
                        if ca not in unique_cas_found:
                            unique_cas_found.add(ca)
                            new_unique_in_msg = True
                    if (
                        new_unique_in_msg
                        and len(unique_cas_found) >= target_signals_count
                    ):
                        print(
                            f" Target {target_signals_count} unique CAs met after {msgs_scanned} msgs."
                        )
                        break
            if len(unique_cas_found) >= target_signals_count:
                break
        print(
            f"Gathered {len(raw_sigs_from_tg)} sigs from {msgs_scanned} msgs ({len(unique_cas_found)} unique)."
        )
        if not raw_sigs_from_tg:
            print("No sigs. Exiting.")
            await client.disconnect()
            return
        if (
            len(unique_cas_found) < target_signals_count
            and msgs_scanned >= max_messages_scan
        ):
            print(
                f"Warn: Only {len(unique_cas_found)} unique CAs (target {target_signals_count})."
            )
    except Exception as e:
        print(f"TG fetch err '{chan}': {e}")
        await client.disconnect()
        return
    finally:
        if client.is_connected():
            await client.disconnect()
            print("Disconnected from TG.")

    print(
        "\n--- Round 1: Initial Data Fetch, MC Approx, Age, Vol/Swaps & Broad Filter ---"
    )
    fetched_signal_ohlcv_cache = {}
    round1_signals_passing_broad_mc_filter = []
    for i, sig_info in enumerate(raw_sigs_from_tg):
        contract, signal_time = sig_info["contract"], sig_info["signal_time"]
        print(f"R1 Processing signal {i+1}/{len(raw_sigs_from_tg)}: {contract[:8]}..")
        pair_addr, token_name = fetch_moralis_pumpswap_pair(contract)
        sig_info["token_name_on_fetch"] = token_name
        dex_creation_ms = None
        if pair_addr:
            time.sleep(0.1)
            dex_creation_ms = fetch_dexscreener_creation_time(pair_addr)
        if dex_creation_ms:
            cr_s = dex_creation_ms / 1000
            cr_dt = datetime.fromtimestamp(cr_s, tz=timezone.utc)
            age_d = signal_time - cr_dt
            sig_info["age_at_call_minutes"] = round(age_d.total_seconds() / 60, 1)
            print(f"  Age:{sig_info['age_at_call_minutes']:.1f}m")
        else:
            print(f"  No DexScreener age for {token_name or contract[:6]}.")
        if pair_addr:
            time.sleep(API_CALL_DELAY / 2)
            pre_sig_vs_data = fetch_pre_signal_volume_swaps_moralis(
                pair_addr, signal_time
            )
            if pre_sig_vs_data and not pre_sig_vs_data.get("error"):
                sig_info["pre_signal_m5_volume_usd"] = pre_sig_vs_data["volume_usd"]
                sig_info["pre_signal_m5_swaps"] = pre_sig_vs_data["swaps"]
                print(
                    f"  Pre-Sig Vol:${pre_sig_vs_data['volume_usd']:,.0f}, Swaps:{pre_sig_vs_data['swaps']}"
                )
            elif pre_sig_vs_data and pre_sig_vs_data.get("error"):
                print(f"  Err pre-sig vol/swaps: {pre_sig_vs_data['error']}")
        if not pair_addr:
            print(f"  No Moralis pair for {contract}. Skip.")
            fetched_signal_ohlcv_cache[(contract, signal_time.isoformat())] = {
                "error": "NO_PAIR",
                **sig_info,
            }
            continue
        time.sleep(API_CALL_DELAY)
        initial_ohlcv_data = fetch_signal_data_for_backtesting(
            pair_addr,
            signal_time,
            timeframe_for_simulation=SIMULATION_TIMEFRAME,
            simulation_window_minutes=5,  # Short window for MC check
        )
        if initial_ohlcv_data.get("error") or not initial_ohlcv_data.get("entry_price"):
            print(
                f"  Err entry for {contract}:{initial_ohlcv_data.get('error','No entry')}. Skip."
            )
            fetched_signal_ohlcv_cache[(contract, signal_time.isoformat())] = {
                **initial_ohlcv_data,
                **sig_info,
            }
            continue
        entry_px_mc = initial_ohlcv_data["entry_price"]
        approx_mc = entry_px_mc * APPROX_TOTAL_SUPPLY
        sig_info["approximated_mc_at_entry"] = approx_mc
        print(f"  ApproxMC:${approx_mc:,.0f}")
        cache_key = (contract, signal_time.isoformat())
        if ROUND1_MIN_MC_USD <= approx_mc <= ROUND1_MAX_MC_USD:
            print(f"    -> Passed R1 MC filter. Fetching full sim data.")
            time.sleep(API_CALL_DELAY)
            full_sim_data = fetch_signal_data_for_backtesting(
                pair_addr,
                signal_time,  # Use original signal_time, not actual_entry_time for consistency
                timeframe_for_simulation=SIMULATION_TIMEFRAME,
                simulation_window_minutes=SIMULATION_WINDOW_MINUTES,
            )
            if full_sim_data.get("error"):
                print(f"    Err full sim data:{full_sim_data['error']}. Skip.")
                fetched_signal_ohlcv_cache[cache_key] = {
                    **initial_ohlcv_data,  # Still cache the initial successful part
                    "error_full_sim": full_sim_data["error"],
                    **sig_info,
                }
                continue
            # Combine initial data (like entry price) with full sim candles
            # Ensure entry_price, actual_entry_time, entry_candle_data are from the full_sim_data
            # if full_sim_data also fetches them, or use the initial ones if full_sim_data doesn't re-fetch entry.
            # The current fetch_signal_data_for_backtesting re-fetches entry, so use its results.
            fetched_signal_ohlcv_cache[cache_key] = {**full_sim_data, **sig_info}
            round1_signals_passing_broad_mc_filter.append(sig_info)
        else:
            print(f"    -> Failed R1 MC filter.")
            # Cache even if it fails R1 MC, useful for debugging or broader analysis later
            fetched_signal_ohlcv_cache[cache_key] = {
                **initial_ohlcv_data,
                "error_full_sim": "Failed R1 MC Filter",  # Custom error
                **sig_info,
            }
    if not round1_signals_passing_broad_mc_filter:
        print("\nNo sigs passed R1 MC. Exit.")
        return
    print(f"\n--- R1: Sim {len(round1_signals_passing_broad_mc_filter)} sigs ---")

    tp_range = generate_param_list(OPTIMIZATION_PARAM_RANGES.get("tp_levels"))
    sl_range = generate_param_list(OPTIMIZATION_PARAM_RANGES.get("sl_levels"))
    tsu_a_list = generate_param_list(
        OPTIMIZATION_PARAM_RANGES.get("ts_up_activation_levels")
    )
    tsu_t_list = generate_param_list(
        OPTIMIZATION_PARAM_RANGES.get("ts_up_trail_percentages")
    )
    tsd_a_list = generate_param_list(
        OPTIMIZATION_PARAM_RANGES.get("ts_down_activation_levels")
    )
    tsd_r_list = generate_param_list(
        OPTIMIZATION_PARAM_RANGES.get("ts_down_recovery_percentages")
    )
    print(
        f"Generated Param Ranges - TP:{len(tp_range)}, SL:{len(sl_range)}, TSU_A:{len(tsu_a_list)}, TSU_T:{len(tsu_t_list)}, TSD_A:{len(tsd_a_list)}, TSD_R:{len(tsd_r_list)}"
    )
    round1_strategy_results = {}
    round1_all_trades_log = []
    actual_strat_count = 0
    strat_combos_for_count = [
        1
        for _1 in tp_range
        for _2 in sl_range
        for _3 in tsu_a_list
        for _4 in tsu_t_list
        if (_3 is None) == (_4 is None)  # Both None or both not None
        for _5 in tsd_a_list
        for _6 in tsd_r_list
        if (_5 is None) == (_6 is None)  # Both None or both not None
    ]
    actual_strat_count = len(strat_combos_for_count)
    cur_strat_num = 0
    print(f"Total R1 strategies to simulate: {actual_strat_count}")

    for tp in tp_range:
        for sl in sl_range:
            for tsua in tsu_a_list:
                for tsut in tsu_t_list:
                    if (tsua is None) != (tsut is None):
                        continue
                    for tsda in tsd_a_list:
                        for tsdr in tsd_r_list:
                            if (tsda is None) != (tsdr is None):
                                continue
                            cur_strat_num += 1
                            parts = [f"TP{tp*100:.0f}", f"SL{sl*100:.0f}"]
                            if tsua:
                                parts.append(f"TSUpA{tsua*100:.0f}_T{tsut*100:.0f}")
                            if tsda:
                                parts.append(f"TSDnA{tsda*100:.0f}_R{tsdr*100:.0f}")
                            strat_desc = "_".join(parts)
                            strat_key = (
                                round(tp, 3),
                                round(sl, 3),
                                round(tsua, 3) if tsua else None,
                                round(tsut, 3) if tsut else None,
                                round(tsda, 3) if tsda else None,
                                round(tsdr, 3) if tsdr else None,
                            )
                            r1_stats = {
                                "total_pnl_percentage": 0.0,
                                "trades": 0,
                                "wins": 0,
                                "losses": 0,
                                "data_errors": 0,
                                "sim_errors": 0,
                                "trades_by_mc": defaultdict(
                                    lambda: {"pnl": 0.0, "count": 0}
                                ),
                            }
                            if (
                                cur_strat_num % 20 == 0
                                or cur_strat_num == 1
                                or cur_strat_num == actual_strat_count
                            ):
                                print(
                                    f"R1 Sim {cur_strat_num}/{actual_strat_count}: {strat_desc}"
                                )
                            for sig_info in round1_signals_passing_broad_mc_filter:
                                ca, sig_t, tk_name, mc_ap, age, swps5, vol5 = (
                                    sig_info["contract"],
                                    sig_info["signal_time"],
                                    sig_info["token_name_on_fetch"],
                                    sig_info["approximated_mc_at_entry"],
                                    sig_info.get("age_at_call_minutes"),
                                    sig_info.get("pre_signal_m5_swaps"),
                                    sig_info.get("pre_signal_m5_volume_usd"),
                                )
                                data_sig = fetched_signal_ohlcv_cache.get(
                                    (ca, sig_t.isoformat())
                                )
                                current_trade_log_entry = {
                                    "contract": ca,
                                    "signal_time": sig_t.isoformat(),
                                    "token_name": tk_name,
                                    "strategy_key": strat_key,
                                    "strategy_descriptor": strat_desc,
                                    "approximated_mc_at_entry": mc_ap,
                                    "age_at_call_minutes": age,
                                    "pre_signal_m5_swaps": swps5,
                                    "pre_signal_m5_volume_usd": vol5,
                                    "pnl_percentage": 0,
                                    "outcome": "INIT",
                                    "exit_details": None,
                                }
                                if (
                                    not data_sig
                                    or data_sig.get("error")
                                    or data_sig.get(
                                        "error_full_sim"
                                    )  # Check for full sim error too
                                    or not data_sig.get("entry_price")
                                    or not data_sig.get("entry_candle_data")
                                    # or not data_sig.get("simulation_candles") # Allow empty sim candles
                                ):
                                    r1_stats["data_errors"] += 1
                                    current_trade_log_entry["outcome"] = (
                                        "R1_DATA_ERR_SIM"
                                    )
                                    err_msg = "CacheMiss"
                                    if data_sig:
                                        err_msg = data_sig.get(
                                            "error_full_sim"
                                        ) or data_sig.get("error", "UnknownCacheError")
                                    current_trade_log_entry["exit_details"] = err_msg

                                    round1_all_trades_log.append(
                                        current_trade_log_entry
                                    )
                                    continue
                                r1_stats["trades"] += 1
                                sim_r = simulate_strategy_on_fetched_data(
                                    data_sig["entry_price"],
                                    data_sig["entry_candle_data"],
                                    data_sig.get("simulation_candles", []),
                                    tp,
                                    sl,
                                    tsua,
                                    tsut,
                                    tsda,
                                    tsdr,
                                    SCALE_OUT_CONFIG,
                                )
                                pnl = sim_r["percentage"]
                                current_trade_log_entry.update(
                                    {
                                        "pnl_percentage": pnl,
                                        "outcome": sim_r["outcome"],
                                        "exit_details": sim_r.get("details"),
                                    }
                                )
                                round1_all_trades_log.append(current_trade_log_entry)
                                r1_stats["total_pnl_percentage"] += pnl
                                if pnl > 1e-9:
                                    r1_stats["wins"] += 1
                                elif pnl < -1e-9:
                                    r1_stats["losses"] += 1
                                if (
                                    "ERROR" in sim_r["outcome"]
                                    or "UNHANDLED" in sim_r["outcome"]
                                ):
                                    r1_stats["sim_errors"] += 1
                                if mc_ap is not None:
                                    r1_stats["trades_by_mc"][mc_ap]["pnl"] += pnl
                                    r1_stats["trades_by_mc"][mc_ap]["count"] += 1
                            round1_strategy_results[strat_key] = r1_stats
                            round1_strategy_results[strat_key][
                                "name_descriptor"
                            ] = strat_desc

    print("\n--- Round 1 Simulation Complete ---")
    if not round1_strategy_results:
        print("No R1 results. Exiting.")
        return

    print(
        f"\n--- R1 Analysis: Deriving Opt MC Ranges for Top {TOP_N_STRATEGIES_FOR_ROUND2} ---"
    )
    sorted_r1_strategies = sorted(
        round1_strategy_results.items(),
        key=lambda x: x[1]["total_pnl_percentage"],
        reverse=True,
    )
    top_n_for_round2 = []
    for i, (s_k, r1_s_stats) in enumerate(
        sorted_r1_strategies[:TOP_N_STRATEGIES_FOR_ROUND2]
    ):
        s_d = r1_s_stats.get("name_descriptor", str(s_k))
        print(
            f"Ana R1 strat:{s_d}(R1 PNL:{r1_s_stats['total_pnl_percentage']*100:.2f}%)"
        )
        s_trades = [
            t
            for t in round1_all_trades_log
            if t["strategy_key"] == s_k
            and t.get("approximated_mc_at_entry") is not None
            and "R1_DATA_ERR_SIM"
            not in t.get("outcome", "")  # Filter out errored trades for MC opt
        ]
        if not s_trades:
            print(f" No valid trades w MC for {s_d}. Skip MC opt.")
            continue
        tot_r1_tr = len(s_trades)
        min_req_tr = int(tot_r1_tr * MIN_TRADE_PERCENTAGE_FOR_MC_FILTER)
        if min_req_tr == 0 and tot_r1_tr > 0:
            min_req_tr = 1

        all_s_mcs = sorted([t["approximated_mc_at_entry"] for t in s_trades])
        if not all_s_mcs:  # Should be caught by s_trades check, but good practice
            print(f" No MCs found for trades of {s_d}. Skip MC opt.")
            continue

        o_min_mc_data, o_max_mc_data = all_s_mcs[0], all_s_mcs[-1]
        best_mc_pnl = -float("inf")
        # Use global MC bounds as initial optimal, or data-derived if tighter
        opt_mc_r = (
            max(ROUND1_MIN_MC_USD, o_min_mc_data),
            min(ROUND1_MAX_MC_USD, o_max_mc_data),
        )

        # Generate potential MC thresholds based on data and config
        mc_threshold_candidates = sorted(
            list(
                set(
                    [ROUND1_MIN_MC_USD]
                    + [
                        mc
                        for mc in np.arange(
                            ROUND1_MIN_MC_USD,
                            ROUND1_MAX_MC_USD + MARKET_CAP_BUCKET_INCREMENT_USD,
                            MARKET_CAP_BUCKET_INCREMENT_USD,
                        )
                    ]
                    + [ROUND1_MAX_MC_USD]
                    + all_s_mcs  # Include actual MCs from trades as potential split points
                )
            )
        )

        # Filter candidates to be within the data's actual MC range for this strategy
        p_min_mcs = [mc for mc in mc_threshold_candidates if mc <= o_max_mc_data]
        p_max_mcs = [mc for mc in mc_threshold_candidates if mc >= o_min_mc_data]

        if not p_min_mcs:
            p_min_mcs.append(o_min_mc_data)
        if not p_max_mcs:
            p_max_mcs.append(o_max_mc_data)
        p_min_mcs = sorted(list(set(p_min_mcs)))
        p_max_mcs = sorted(list(set(p_max_mcs)))

        for c_min in p_min_mcs:
            for c_max in p_max_mcs:
                if (
                    c_min > c_max
                    or (c_max - c_min) < (MARKET_CAP_BUCKET_INCREMENT_USD / 2)
                    and c_min != c_max
                ):
                    continue  # Ensure valid range and min width

                sub_tr = [
                    t
                    for t in s_trades  # s_trades is already filtered for non-error
                    if c_min <= t["approximated_mc_at_entry"] <= c_max
                ]
                if len(sub_tr) < min_req_tr:
                    continue
                pnl_s = sum(t["pnl_percentage"] for t in sub_tr)
                if pnl_s > best_mc_pnl:
                    best_mc_pnl = pnl_s
                    opt_mc_r = (int(c_min), int(c_max))  # Store as int

        print(
            f"  Opt MC for {s_d}:${opt_mc_r[0]:,.0f}-${opt_mc_r[1]:,.0f}(PNL:{best_mc_pnl*100:.2f}%)"
        )
        top_n_for_round2.append(
            {
                "strategy_key": s_k,
                "name_descriptor": s_d,
                "optimal_min_mc": opt_mc_r[0],
                "optimal_max_mc": opt_mc_r[1],
            }
        )
    if not top_n_for_round2:
        print(
            "\nNo strats for R2 (MC optimization failed or no strategies left). Using R1 results for final report."
        )
        # Proceed to R1 reporting directly, skip R2 sim
        round2_strat_results = {}  # Ensure it's defined for later checks
        round2_all_trades_log = []
    else:
        print(
            f"\n--- R2: Re-sim {len(top_n_for_round2)} strats with custom MC filters ---"
        )
        round2_strat_results = {}
        round2_all_trades_log = []
        for r2_s_info in top_n_for_round2:
            s_k, s_d, min_mc, max_mc = (
                r2_s_info["strategy_key"],
                r2_s_info["name_descriptor"],
                r2_s_info["optimal_min_mc"],
                r2_s_info["optimal_max_mc"],
            )
            tp_r2, sl_r2, tsua_r2, tsut_r2, tsda_r2, tsdr_r2 = (
                s_k  # Unpack strategy key
            )
            print(f"R2 Sim:{s_d}(MC Filt:${min_mc:,.0f}-${max_mc:,.0f})")

            current_portfolio_balance_r2 = INITIAL_PORTFOLIO_BALANCE_USD
            r2_stats = {
                "total_weighted_pnl_percentage": 0.0,  # Sum of PNLs
                "trades_initiated": 0,
                "tp_full_hits": 0,
                "sl_full_hits": 0,
                "ts_up_full_hits": 0,
                "ts_down_full_hits": 0,
                "time_limit_sells_remaining": 0,
                "scale_out_events_count": 0,  # Sum of scale-out actions
                "all_sold_via_scale_outs_count": 0,  # Trades that fully exited via scale-outs
                "data_fetch_errors": 0,
                "sim_run_errors": 0,
                "portfolio_balance_usd_evolution": [current_portfolio_balance_r2],
                "individual_trade_final_pnl_percentages": [],
                "trade_token_names": [],
                "market_cap_performance": defaultdict(
                    lambda: {"wins": 0, "losses": 0, "trades": 0, "pnl_sum": 0.0}
                ),
            }

            # Iterate through signals that passed R1 broad MC (or all if R1 filter was very broad)
            # These signals already have their full OHLCV data fetched and cached.
            for sig_info_r2 in round1_signals_passing_broad_mc_filter:
                ca_r2, sig_t_r2, tk_name_r2, approx_mc_r2 = (
                    sig_info_r2["contract"],
                    sig_info_r2["signal_time"],
                    sig_info_r2["token_name_on_fetch"],
                    sig_info_r2["approximated_mc_at_entry"],
                )
                age_mins_r2, pre_m5s_r2, pre_m5v_r2 = (
                    sig_info_r2.get("age_at_call_minutes"),
                    sig_info_r2.get("pre_signal_m5_swaps"),
                    sig_info_r2.get("pre_signal_m5_volume_usd"),
                )

                # Apply this R2 strategy's specific MC filter
                if not (approx_mc_r2 is not None and min_mc <= approx_mc_r2 <= max_mc):
                    continue

                d_s_r2 = fetched_signal_ohlcv_cache.get((ca_r2, sig_t_r2.isoformat()))
                r2_l = {  # Log entry for this trade in R2
                    "signal_contract": ca_r2,
                    "signal_time": sig_t_r2.isoformat(),
                    "token_name": tk_name_r2,
                    "strategy_descriptor": s_d,  # R2 strategy descriptor
                    "tp_perc": tp_r2,
                    "sl_perc": sl_r2,
                    "ts_up_act_p": tsua_r2,
                    "ts_up_trail_p": tsut_r2,
                    "ts_down_act_p": tsda_r2,
                    "ts_down_rec_p": tsdr_r2,
                    "approximated_mc_at_entry": approx_mc_r2,
                    "age_at_call_minutes": age_mins_r2,
                    "pre_signal_m5_swaps": pre_m5s_r2,
                    "pre_signal_m5_volume_usd": pre_m5v_r2,
                    "custom_mc_filter_min": min_mc,
                    "custom_mc_filter_max": max_mc,
                    "entry_price": None,
                    "exit_price": None,
                    "final_trade_pnl_percentage": 0,
                    "outcome_summary": "INIT",
                    "exit_details_log": None,
                    "portfolio_balance_before_trade_usd": current_portfolio_balance_r2,
                    "portfolio_balance_after_trade_usd": current_portfolio_balance_r2,
                }

                if (
                    not d_s_r2
                    or d_s_r2.get("error")
                    or d_s_r2.get("error_full_sim")
                    or not d_s_r2.get("entry_price")
                    or not d_s_r2.get("entry_candle_data")
                ):
                    r2_stats["data_fetch_errors"] += 1
                    r2_l["outcome_summary"] = "R2_DATA_ERR"
                    err_msg_r2 = "CacheMiss_R2"
                    if d_s_r2:
                        err_msg_r2 = d_s_r2.get("error_full_sim") or d_s_r2.get(
                            "error", "UnknownCacheError_R2"
                        )
                    r2_l["exit_details_log"] = err_msg_r2
                    round2_all_trades_log.append(r2_l)
                    continue

                r2_stats["trades_initiated"] += 1
                r2_l["entry_price"] = d_s_r2["entry_price"]
                r2_stats["trade_token_names"].append(
                    tk_name_r2 if tk_name_r2 else ca_r2[:6] + "..."
                )

                if (
                    current_portfolio_balance_r2 < TRADE_SIZE_USD
                    and r2_stats["trades_initiated"] > 1
                ):  # Allow first trade even if balance is low
                    r2_l["outcome_summary"] = "INSUFF_BAL_R2"
                    round2_all_trades_log.append(r2_l)
                    # Don't append to portfolio evolution or PNLs if trade not taken
                    continue

                actual_trade_size = (
                    min(TRADE_SIZE_USD, current_portfolio_balance_r2)
                    if current_portfolio_balance_r2 > 0
                    else 0
                )
                if actual_trade_size == 0 and r2_stats["trades_initiated"] > 1:  # Broke
                    r2_l["outcome_summary"] = "BROKE_CANT_TRADE_R2"
                    round2_all_trades_log.append(r2_l)
                    continue

                sim_r_r2 = simulate_strategy_on_fetched_data(
                    d_s_r2["entry_price"],
                    d_s_r2["entry_candle_data"],
                    d_s_r2.get("simulation_candles", []),
                    tp_r2,
                    sl_r2,
                    tsua_r2,
                    tsut_r2,
                    tsda_r2,
                    tsdr_r2,
                    SCALE_OUT_CONFIG,
                )

                pnl_r2 = sim_r_r2[
                    "percentage"
                ]  # This is the raw PNL percentage for the trade itself
                pnl_usd_r2 = pnl_r2 * actual_trade_size

                current_portfolio_balance_r2 = max(
                    0, current_portfolio_balance_r2 + pnl_usd_r2
                )

                r2_stats["portfolio_balance_usd_evolution"].append(
                    current_portfolio_balance_r2
                )
                r2_stats["individual_trade_final_pnl_percentages"].append(
                    pnl_r2
                )  # Store raw PNL
                r2_l.update(
                    {
                        "outcome_summary": sim_r_r2["outcome"],
                        "final_trade_pnl_percentage": pnl_r2,
                        "exit_price": sim_r_r2.get("exit_price"),
                        "exit_details_log": sim_r_r2.get("details"),
                        "portfolio_balance_after_trade_usd": current_portfolio_balance_r2,
                    }
                )
                round2_all_trades_log.append(r2_l)

                # This is sum of PNL percentages, not portfolio growth.
                # For portfolio growth, use (final_pf / initial_pf - 1)
                r2_stats["total_weighted_pnl_percentage"] += pnl_r2

                out_r2 = sim_r_r2["outcome"]
                if "FINAL_TP_HIT" in out_r2:
                    r2_stats["tp_full_hits"] += 1
                elif "INITIAL_SL_HIT_REMAINING" in out_r2:
                    r2_stats["sl_full_hits"] += 1
                elif "TS_UP_HIT_REMAINING" in out_r2:
                    r2_stats["ts_up_full_hits"] += 1
                elif "TS_DOWN_RECOVERY_HIT_REMAINING" in out_r2:
                    r2_stats["ts_down_full_hits"] += 1
                elif "TIME_LIMIT_SELL_REMAINING" in out_r2:
                    r2_stats["time_limit_sells_remaining"] += 1
                elif "ALL_SOLD_VIA_SCALE_OUTS" in out_r2:
                    r2_stats["all_sold_via_scale_outs_count"] += 1
                elif "ERROR" in out_r2 or "UNHANDLED" in out_r2:
                    r2_stats["sim_run_errors"] += 1

                if "Scale@" in (sim_r_r2.get("details", "") or ""):
                    r2_stats["scale_out_events_count"] += (
                        sim_r_r2.get("details", "")
                    ).count("Scale@")

                if approx_mc_r2 is not None:
                    b_s = (
                        int(approx_mc_r2 // MARKET_CAP_BUCKET_INCREMENT_USD)
                        * MARKET_CAP_BUCKET_INCREMENT_USD
                    )
                    b_e = b_s + MARKET_CAP_BUCKET_INCREMENT_USD
                    b_l = f"${int(b_s/1000):,}k-${int(b_e/1000):,}k"

                    r2_stats["market_cap_performance"][b_l]["trades"] += 1
                    r2_stats["market_cap_performance"][b_l]["pnl_sum"] += pnl_r2
                    if pnl_r2 > 1e-9:
                        r2_stats["market_cap_performance"][b_l]["wins"] += 1
                    elif pnl_r2 < -1e-9:
                        r2_stats["market_cap_performance"][b_l]["losses"] += 1

            round2_strat_results[s_k] = r2_stats
            round2_strat_results[s_k]["name_descriptor"] = s_d
        print("\n\n--- Round 2 Sim Complete ---")

    export_csv = input("\nExport CSVs? (yes/no):").strip().lower() == "yes"
    if export_csv:
        if round1_all_trades_log:
            csv_r1 = f"r1_trades_{datetime.now().strftime('%y%m%d_%H%M')}.csv"
            print(f"\nExport R1 logs ({len(round1_all_trades_log)}) to {csv_r1}...")
            fset1 = set()
            for r_dict in round1_all_trades_log:
                fset1.update(r_dict.keys())
            fns1 = sorted(list(fset1))
            try:
                with open(csv_r1, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fns1, extrasaction="ignore")
                    w.writeheader()
                    for r_dict in round1_all_trades_log:
                        rw = {fld: r_dict.get(fld, "") for fld in fns1}
                        for fld, val in rw.items():  # Formatting for Excel
                            if isinstance(val, float):
                                if fld == "approximated_mc_at_entry":
                                    rw[fld] = f'="{val:.0f}"'
                                elif fld == "pnl_percentage":
                                    rw[fld] = f'="{val:.6f}"'
                                elif fld in ["pre_signal_m5_volume_usd"]:
                                    rw[fld] = f'="{val:.2f}"'
                        w.writerow(rw)
                print(f" -> {csv_r1}")
            except Exception as e:
                print(f"R1 CSV Err:{e}")

        # Ensure round2_all_trades_log is defined even if R2 didn't run fully
        if "round2_all_trades_log" in locals() and round2_all_trades_log:
            csv_r2 = f"r2_trades_{datetime.now().strftime('%y%m%d_%H%M')}.csv"
            print(f"\nExport R2 logs ({len(round2_all_trades_log)}) to {csv_r2}...")
            fset2 = set()
            for r_dict in round2_all_trades_log:
                fset2.update(r_dict.keys())
            fns2 = sorted(list(fset2))
            try:
                with open(csv_r2, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fns2, extrasaction="ignore")
                    w.writeheader()
                    for r_dict in round2_all_trades_log:
                        rw = {fld: r_dict.get(fld, "") for fld in fns2}
                        for fld, val in rw.items():  # Formatting for Excel
                            if isinstance(val, float):
                                if fld in ["entry_price", "exit_price"]:
                                    rw[fld] = f'="{val:.12f}"'
                                elif fld == "final_trade_pnl_percentage":
                                    rw[fld] = f'="{val:.6f}"'
                                elif fld in [
                                    "portfolio_balance_after_trade_usd",
                                    "portfolio_balance_before_trade_usd",
                                ]:
                                    rw[fld] = f'="{val:.2f}"'
                                elif fld == "approximated_mc_at_entry":
                                    rw[fld] = f'="{val:.0f}"'
                                elif fld in ["pre_signal_m5_volume_usd"]:
                                    rw[fld] = f'="{val:.2f}"'
                        w.writerow(rw)
                print(f" -> {csv_r2}")
            except Exception as e:
                print(f"R2 CSV Err:{e}")
    else:
        print("\nCSV export skipped.")

    final_report_results = {}
    final_sorted_strategies = []
    log_to_use_for_final_winrate_calc = []
    # Ensure top_n_for_round2_for_reporting is defined
    top_n_for_round2_for_reporting = (
        top_n_for_round2 if "top_n_for_round2" in locals() and top_n_for_round2 else []
    )

    if "round2_strat_results" in locals() and round2_strat_results:
        print("\n--- Reporting on ROUND 2 Optimized Strategies ---")
        final_report_results = round2_strat_results
        log_to_use_for_final_winrate_calc = (
            round2_all_trades_log if "round2_all_trades_log" in locals() else []
        )
        report_title_prefix = "ROUND 2 Optimized"
    elif "round1_strategy_results" in locals() and round1_strategy_results:
        print(
            "\n--- Reporting on ROUND 1 Strategies (R2 did not run or no results) ---"
        )
        final_report_results = round1_strategy_results
        log_to_use_for_final_winrate_calc = (
            round1_all_trades_log if "round1_all_trades_log" in locals() else []
        )
        report_title_prefix = "ROUND 1"
    else:
        print("No strategy results available from any round to report or plot.")
        return

    if final_report_results:
        final_sorted_strategies = sorted(
            final_report_results.items(),
            key=lambda x: (
                x[1].get("portfolio_balance_usd_evolution", [])[-1]
                if x[1].get("portfolio_balance_usd_evolution")
                else (
                    x[1].get(
                        "total_weighted_pnl_percentage",
                        x[1].get("total_pnl_percentage", -float("inf")),
                    )
                )
            ),
            reverse=True,
        )

    if not final_sorted_strategies:
        print(f"No {report_title_prefix} strategies to report.")
        return

    print(f"\n--- Top Performing {report_title_prefix} Strategies ---")
    for i, (key, st) in enumerate(final_sorted_strategies[:10]):
        desc = st.get("name_descriptor", "S")
        final_pf = st.get(
            "portfolio_balance_usd_evolution", [INITIAL_PORTFOLIO_BALANCE_USD]
        )[-1]
        pf_g = (final_pf / INITIAL_PORTFOLIO_BALANCE_USD - 1) * 100

        # Win rate calculation based on actual trade outcomes for this strategy
        trades_for_this_strat = [
            t
            for t in log_to_use_for_final_winrate_calc
            if t.get("strategy_descriptor") == desc
        ]

        # For R2, also match MC filters if available in log
        if report_title_prefix == "ROUND 2 Optimized":
            mc_min_r2, mc_max_r2 = -1, -1
            for r2_info_rep in top_n_for_round2_for_reporting:
                if r2_info_rep["strategy_key"] == key:
                    mc_min_r2 = r2_info_rep["optimal_min_mc"]
                    mc_max_r2 = r2_info_rep["optimal_max_mc"]
                    break
            if mc_min_r2 != -1:  # if MC filter was found for this R2 strategy
                trades_for_this_strat = [
                    t
                    for t in trades_for_this_strat
                    if t.get("custom_mc_filter_min") == mc_min_r2
                    and t.get("custom_mc_filter_max") == mc_max_r2
                ]

        pnl_key_rep = (
            "pnl_percentage"
            if report_title_prefix == "ROUND 1"
            else "final_trade_pnl_percentage"
        )
        outcome_key_rep = (
            "outcome" if report_title_prefix == "ROUND 1" else "outcome_summary"
        )

        # Filter out non-simulation outcomes for win rate
        simulated_trades_for_strat = [
            t
            for t in trades_for_this_strat
            if t.get(outcome_key_rep, "ERROR")
            not in [
                "R1_DATA_ERR_SIM",
                "R2_DATA_ERR",
                "INIT",
                "CacheMiss",
                "NO_PAIR",
                "Failed R1 MC Filter",
                "INSUFF_BAL_R2",
                "BROKE_CANT_TRADE_R2",
                # Add other non-sim error codes if any
            ]
        ]

        wins_rep = sum(
            1 for t in simulated_trades_for_strat if t.get(pnl_key_rep, 0) > 1e-9
        )
        losses_rep = sum(
            1 for t in simulated_trades_for_strat if t.get(pnl_key_rep, 0) < -1e-9
        )
        concluded_trades_count = (
            wins_rep + losses_rep
        )  # Trades that resulted in win or loss

        win_r = (
            (wins_rep / concluded_trades_count * 100)
            if concluded_trades_count > 0
            else 0.0
        )

        mc_f_info = ""
        if report_title_prefix == "ROUND 2 Optimized":
            for r2i in top_n_for_round2_for_reporting:
                if r2i["strategy_key"] == key:
                    mc_f_info = f"(MCF:${r2i['optimal_min_mc']:,.0f}-${r2i['optimal_max_mc']:,.0f})"
                    break
        print(f"\n{i+1}. {desc} {mc_f_info}")
        print(f" Final Portfolio:${final_pf:.2f}({pf_g:.2f}%)")
        print(
            f" Trades Initiated (filtered by MC if R2): {st.get('trades_initiated', len(simulated_trades_for_strat))}"
        )  # Use stat from R2 if available
        print(
            f" Concluded Trades (for Win Rate): {concluded_trades_count} (Wins: {wins_rep}, Losses: {losses_rep})"
        )

        tp_h, sl_h, tsu_h, tsd_h, tls_r, sco_all_sold_e, sco_events = (
            st.get("tp_full_hits", 0),
            st.get("sl_full_hits", 0),
            st.get("ts_up_full_hits", 0),
            st.get("ts_down_full_hits", 0),
            st.get("time_limit_sells_remaining", 0),
            st.get("all_sold_via_scale_outs_count", 0),
            st.get("scale_out_events_count", 0),  # This is total scale out actions
        )
        print(
            f" Exit Types: TPF:{tp_h},SLF:{sl_h},TSUF:{tsu_h},TSDF:{tsd_h},TLSR:{tls_r},FullScO:{sco_all_sold_e} (Total ScO actions: {sco_events})"
        )
        print(f" WinRate(Wins/Concluded):{win_r:.2f}%")
        print(
            f" DataFetchErr:{st.get('data_fetch_errors',0)},SimRunErr:{st.get('sim_run_errors',0)}"
        )

    if final_sorted_strategies:
        fig_portfolio, ax_portfolio_main = plt.subplots(figsize=(15, 8))
        plot_colors = ["tab:blue", "tab:green", "tab:purple", "tab:red", "tab:orange"]
        plotted_count = 0
        for i, (top_final_k, top_final_s) in enumerate(
            final_sorted_strategies[: len(plot_colors)]
        ):
            top_final_d = top_final_s.get("name_descriptor", "TopS")
            pf_evo = top_final_s.get("portfolio_balance_usd_evolution", [])
            plot_mc_f = ""
            if report_title_prefix == "ROUND 2 Optimized":
                for r2i_p in top_n_for_round2_for_reporting:
                    if r2i_p["strategy_key"] == top_final_k:
                        plot_mc_f = f" (MCF:${r2i_p['optimal_min_mc']:,.0f}-${r2i_p['optimal_max_mc']:,.0f})"
                        break
            plot_label = (
                f"{top_final_d}{plot_mc_f} - Final: ${pf_evo[-1]:.2f}"
                if pf_evo
                else top_final_d
            )
            if pf_evo and len(pf_evo) > 1:
                trade_nums = range(len(pf_evo))
                ax_portfolio_main.plot(
                    trade_nums,
                    pf_evo,
                    color=plot_colors[plotted_count],
                    marker="o",
                    ms=4,
                    ls="-",
                    zorder=len(plot_colors) - plotted_count,
                    label=plot_label,
                )
                plotted_count += 1

        if plotted_count > 0:
            ax_portfolio_main.set_xlabel("Trade Number")
            ax_portfolio_main.set_ylabel("Portfolio Balance (USD)")
            ax_portfolio_main.tick_params(axis="y")
            ax_portfolio_main.grid(True, ls="--", alpha=0.7)
            ax_portfolio_main.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax_portfolio_main.legend(fontsize="small", loc="best")
            fig_portfolio.tight_layout(rect=[0, 0.05, 1, 0.95])
            plt.title(
                f"Portfolio Evolution for Top {plotted_count} Strategies\nInitial:${INITIAL_PORTFOLIO_BALANCE_USD:.0f},TradeSize:${TRADE_SIZE_USD:.0f} (or less if balance low)",
                fontsize=10,
            )
            plt.show()
        else:
            print("\nNo strategies with sufficient data to plot portfolio evolution.")

        if final_sorted_strategies:  # Plot MC performance for the #1 strategy
            _, top_overall_s_for_mc_plot = final_sorted_strategies[0]
            top_overall_d_for_mc_plot = top_overall_s_for_mc_plot.get(
                "name_descriptor", "TopOverallS"
            )
            mc_perf_final = top_overall_s_for_mc_plot.get("market_cap_performance")
            if mc_perf_final and isinstance(mc_perf_final, dict):  # Ensure it's a dict
                plot_mc_f_for_mc_plot = ""
                if report_title_prefix == "ROUND 2 Optimized":
                    for r2i_mcplot_inner in top_n_for_round2_for_reporting:
                        if (
                            r2i_mcplot_inner["strategy_key"]
                            == final_sorted_strategies[0][0]
                        ):  # Key of top strategy
                            plot_mc_f_for_mc_plot = f"\n(MCF: ${r2i_mcplot_inner['optimal_min_mc']:,.0f}-${r2i_mcplot_inner['optimal_max_mc']:,.0f})"
                            break

                def s_key_mc_b(bl_tuple):  # input is tuple (bucket_label, data_dict)
                    bl = bl_tuple[0]
                    try:
                        return int(bl.split("$")[1].split("k")[0].replace(",", ""))
                    except:
                        return float("inf")

                # Sort items (tuples of key, value) from the defaultdict
                sorted_mc_perf_items = sorted(mc_perf_final.items(), key=s_key_mc_b)

                sb_labs_f = [item[0] for item in sorted_mc_perf_items]
                wins_f = [item[1]["wins"] for item in sorted_mc_perf_items]
                losses_f = [item[1]["losses"] for item in sorted_mc_perf_items]

                if any(item[1]["trades"] for item in sorted_mc_perf_items):
                    x_f = np.arange(len(sb_labs_f))
                    w_f = 0.35
                    fig_mc_f, ax_mc_f = plt.subplots(figsize=(12, 7))
                    r1_f = ax_mc_f.bar(
                        x_f - w_f / 2, wins_f, w_f, label="Wins", color="mediumseagreen"
                    )
                    r2_f = ax_mc_f.bar(
                        x_f + w_f / 2, losses_f, w_f, label="Losses", color="lightcoral"
                    )
                    ax_mc_f.set_ylabel("Num Trades")
                    ax_mc_f.set_title(
                        f"Outcomes by MC Bucket: {top_overall_d_for_mc_plot}{plot_mc_f_for_mc_plot}"
                    )
                    ax_mc_f.set_xticks(x_f)
                    ax_mc_f.set_xticklabels(
                        sb_labs_f, rotation=45, ha="right", fontsize=9
                    )
                    ax_mc_f.legend()
                    ax_mc_f.grid(axis="y", ls="--", alpha=0.7)

                    def autolabel(rs_bars, ax_target):
                        [
                            ax_target.annotate(
                                f"{h_val}",
                                xy=(bar.get_x() + bar.get_width() / 2, h_val),
                                xytext=(0, 3),
                                textcoords="offset points",
                                ha="center",
                                va="bottom",
                                fontsize=8,
                            )
                            for bar in rs_bars
                            if (h_val := bar.get_height()) > 0
                        ]

                    autolabel(r1_f, ax_mc_f)
                    autolabel(r2_f, ax_mc_f)
                    fig_mc_f.tight_layout()
                    plt.show()

    if final_sorted_strategies:
        _, best_final_strategy_stats_post = final_sorted_strategies[0]
        best_final_strategy_descriptor_post = best_final_strategy_stats_post.get(
            "name_descriptor", "TopFinalStrategy"
        )
        print(
            f"\n--- Post-Simulation Analysis for Best Strategy: {best_final_strategy_descriptor_post} ---"
        )

        log_for_post_analysis = []
        mc_min_post, mc_max_post = -1, -1

        if (
            report_title_prefix == "ROUND 2 Optimized"
            and "round2_all_trades_log" in locals()
            and round2_all_trades_log
        ):
            log_for_post_analysis = round2_all_trades_log
            # Get MC filters for the best R2 strategy
            for r2_info_post in top_n_for_round2_for_reporting:
                if (
                    r2_info_post["strategy_key"] == final_sorted_strategies[0][0]
                ):  # Key of top strategy
                    mc_min_post = r2_info_post["optimal_min_mc"]
                    mc_max_post = r2_info_post["optimal_max_mc"]
                    break
        elif "round1_all_trades_log" in locals() and round1_all_trades_log:
            log_for_post_analysis = round1_all_trades_log

        # Filter trades for the *specific* best strategy (descriptor and MC if R2)
        trades_of_best_overall_strat = []
        if report_title_prefix == "ROUND 2 Optimized" and mc_min_post != -1:
            trades_of_best_overall_strat = [
                log
                for log in log_for_post_analysis
                if log.get("strategy_descriptor") == best_final_strategy_descriptor_post
                and log.get("custom_mc_filter_min") == mc_min_post
                and log.get("custom_mc_filter_max") == mc_max_post
                and log.get("outcome_summary", "ERROR")
                not in [
                    "R2_DATA_ERR",
                    "INIT",
                    "INSUFF_BAL_R2",
                    "BROKE_CANT_TRADE_R2",
                ]  # etc.
            ]
        else:  # R1 or R2 strategy without specific MC match (should not happen if R2 logic is correct)
            trades_of_best_overall_strat = [
                log
                for log in log_for_post_analysis
                if log.get("strategy_descriptor") == best_final_strategy_descriptor_post
                and log.get("outcome", "ERROR")
                not in [
                    "R1_DATA_ERR_SIM",
                    "INIT",
                    "CacheMiss",
                    "NO_PAIR",
                    "Failed R1 MC Filter",
                ]  # etc.
            ]

        if not trades_of_best_overall_strat:
            print(
                "No successfully simulated trades for best overall strategy to analyze for post-filters."
            )
        else:
            print(
                f"Analyzing {len(trades_of_best_overall_strat)} trades of the best strategy for pre-signal filters:"
            )
            pnl_k_post = (
                "final_trade_pnl_percentage"
                if "final_trade_pnl_percentage" in trades_of_best_overall_strat[0]
                else "pnl_percentage"
            )

            for min_age in POST_ANALYSIS_THRESHOLDS["age_minutes"] + [0]:
                for min_swaps in POST_ANALYSIS_THRESHOLDS["pre_signal_m5_swaps"] + [0]:
                    for min_vol in POST_ANALYSIS_THRESHOLDS[
                        "pre_signal_m5_volume_usd"
                    ] + [0]:
                        filt_trades = [
                            t
                            for t in trades_of_best_overall_strat
                            if (
                                min_age == 0
                                or (
                                    t.get("age_at_call_minutes") is not None
                                    and t["age_at_call_minutes"] >= min_age
                                )
                            )
                            and (
                                min_swaps == 0
                                or (
                                    t.get("pre_signal_m5_swaps") is not None
                                    and t["pre_signal_m5_swaps"] >= min_swaps
                                )
                            )
                            and (
                                min_vol == 0
                                or (
                                    t.get("pre_signal_m5_volume_usd") is not None
                                    and t["pre_signal_m5_volume_usd"] >= min_vol
                                )
                            )
                        ]
                        if not filt_trades:
                            continue

                        wins_post = sum(
                            1 for t in filt_trades if t.get(pnl_k_post, 0) > 1e-9
                        )
                        losses_post = sum(
                            1 for t in filt_trades if t.get(pnl_k_post, 0) < -1e-9
                        )
                        num_tr_filt = len(filt_trades)
                        win_loss_filt = wins_post + losses_post
                        win_r_filt = (
                            (wins_post / win_loss_filt * 100)
                            if win_loss_filt > 0
                            else 0.0
                        )
                        tot_pnl_filt = sum(t.get(pnl_k_post, 0) for t in filt_trades)
                        avg_pnl_filt = (
                            (tot_pnl_filt / num_tr_filt * 100)
                            if num_tr_filt > 0
                            else 0.0
                        )

                        # Portfolio simulation with these filters
                        temp_pf_post = INITIAL_PORTFOLIO_BALANCE_USD
                        for t_post in filt_trades:
                            pnl_val_post = t_post.get(pnl_k_post, 0)
                            actual_trade_size_post = (
                                min(TRADE_SIZE_USD, temp_pf_post)
                                if temp_pf_post > 0
                                else 0
                            )
                            temp_pf_post = max(
                                0,
                                temp_pf_post + (pnl_val_post * actual_trade_size_post),
                            )
                        final_pf_post_filt = temp_pf_post
                        final_pf_pnl_pct_post_filt = (
                            final_pf_post_filt / INITIAL_PORTFOLIO_BALANCE_USD - 1
                        ) * 100

                        print(
                            f" Filter:Age>={min_age}m,Swps>={min_swaps},Vol>=${min_vol:,.0f} -> Tr:{num_tr_filt},W:{wins_post},L:{losses_post},WR:{win_r_filt:.1f}%,AvgPNL:{avg_pnl_filt:.1f}%,TotSumPNL:{tot_pnl_filt*100:.1f}%,FinalPfPNL:{final_pf_pnl_pct_post_filt:.1f}%"
                        )

    # --- Save the Best Strategy to JSON ---
    if final_sorted_strategies:
        best_strat_key, best_strat_stats = final_sorted_strategies[0]

        tp_orig, sl_orig, tsua_orig, tsut_orig, tsda_orig, tsdr_orig = best_strat_key
        base_best_strat_descriptor = best_strat_stats.get(
            "name_descriptor", "UnnamedBestStrategy"
        )

        params_for_json = {
            "take_profit_percent": round(tp_orig * 100, 2),
            "stop_loss_percent": round(sl_orig * 100, 2),
            "scale_out_levels_percent": [
                round(r["level_percent"] * 100, 2) for r in SCALE_OUT_CONFIG
            ],
            "scale_out_sell_percentages": [
                round(r["sell_fraction"], 2) for r in SCALE_OUT_CONFIG
            ],
            "ts_up_activation_percent": (
                round(tsua_orig * 100, 2) if tsua_orig is not None else None
            ),
            "ts_up_percentage": (
                round(tsut_orig * 100, 2) if tsut_orig is not None else None
            ),
            "ts_down_activation_percent": (
                round(tsda_orig * 100, 2) if tsda_orig is not None else None
            ),
            "ts_down_percentage": (
                round(tsdr_orig * 100, 2) if tsdr_orig is not None else None
            ),
            "trade_size_usd": float(TRADE_SIZE_USD),
            "max_trade_duration_minutes": int(SIMULATION_WINDOW_MINUTES),
            "min_token_age_minutes": 0,
            "min_pre_signal_m5_swaps": 0,
            "min_volume_5m_usd": 0,
        }

        min_mc_json = ROUND1_MIN_MC_USD  # Default
        max_mc_json = ROUND1_MAX_MC_USD  # Default

        if (
            report_title_prefix == "ROUND 2 Optimized"
            and top_n_for_round2_for_reporting
        ):
            for r2_info in top_n_for_round2_for_reporting:
                if r2_info["strategy_key"] == best_strat_key:
                    min_mc_json = r2_info["optimal_min_mc"]
                    max_mc_json = r2_info["optimal_max_mc"]
                    break

        params_for_json["min_marketcap"] = int(min_mc_json)
        params_for_json["max_marketcap"] = int(max_mc_json)

        mc_filter_string_for_identifier = (
            f"MCF{int(min_mc_json/1000)}k-{int(max_mc_json/1000)}k"
        )
        json_strategy_prefix = (
            "BestOptimized_"
            if report_title_prefix == "ROUND 2 Optimized"
            else "BestOverall_"
        )
        strategy_identifier_json = f"{json_strategy_prefix}{base_best_strat_descriptor}_{mc_filter_string_for_identifier}"

        perf_summary_json = {}
        final_pf_value_json = best_strat_stats.get(
            "portfolio_balance_usd_evolution", [INITIAL_PORTFOLIO_BALANCE_USD]
        )[-1]
        final_portfolio_pnl_percent_json = (
            final_pf_value_json / INITIAL_PORTFOLIO_BALANCE_USD - 1
        ) * 100
        perf_summary_json["final_portfolio_pnl_percent"] = round(
            final_portfolio_pnl_percent_json, 2
        )
        perf_summary_json["score"] = round(
            final_portfolio_pnl_percent_json, 2
        )  # Using final PNL as score

        # Filter trades for the best strategy to calculate its specific metrics for JSON
        trades_for_json_metrics = []
        pnl_key_for_json_metrics = "pnl_percentage"
        outcome_key_for_json_metrics = "outcome"

        if report_title_prefix == "ROUND 2 Optimized":
            pnl_key_for_json_metrics = "final_trade_pnl_percentage"
            outcome_key_for_json_metrics = "outcome_summary"
            trades_for_json_metrics = [
                t
                for t in log_to_use_for_final_winrate_calc
                if t.get("strategy_descriptor") == base_best_strat_descriptor
                and t.get("custom_mc_filter_min") == min_mc_json
                and t.get("custom_mc_filter_max") == max_mc_json
                and t.get(outcome_key_for_json_metrics, "ERROR")
                not in ["R2_DATA_ERR", "INIT", "INSUFF_BAL_R2", "BROKE_CANT_TRADE_R2"]
            ]
        else:  # ROUND 1
            trades_for_json_metrics = [
                t
                for t in log_to_use_for_final_winrate_calc
                if t.get("strategy_descriptor") == base_best_strat_descriptor
                and t.get(outcome_key_for_json_metrics, "ERROR")
                not in [
                    "R1_DATA_ERR_SIM",
                    "INIT",
                    "CacheMiss",
                    "NO_PAIR",
                    "Failed R1 MC Filter",
                ]
            ]

        num_actual_trades_json = len(trades_for_json_metrics)
        perf_summary_json["number_of_trades"] = num_actual_trades_json

        all_pnls_for_json = [
            t.get(pnl_key_for_json_metrics, 0) for t in trades_for_json_metrics
        ]

        if num_actual_trades_json > 0:
            total_pnl_sum_for_json = sum(all_pnls_for_json) * 100
            perf_summary_json["total_pnl_percent"] = round(
                total_pnl_sum_for_json, 2
            )  # Sum of PNLs as %
            perf_summary_json["average_pnl_per_trade_percent"] = round(
                total_pnl_sum_for_json / num_actual_trades_json, 2
            )

            wins_json = sum(1 for pnl in all_pnls_for_json if pnl > 1e-9)
            losses_json = sum(1 for pnl in all_pnls_for_json if pnl < -1e-9)
            win_loss_trades_count_json = wins_json + losses_json
            perf_summary_json["win_rate_percent"] = round(
                (
                    (wins_json / win_loss_trades_count_json * 100)
                    if win_loss_trades_count_json > 0
                    else 0
                ),
                2,
            )

            market_caps_at_entry_json = [
                t.get("approximated_mc_at_entry")
                for t in trades_for_json_metrics
                if t.get("approximated_mc_at_entry") is not None
            ]
            if market_caps_at_entry_json:
                perf_summary_json["average_entry_market_cap"] = int(
                    round(
                        sum(market_caps_at_entry_json) / len(market_caps_at_entry_json)
                    )
                )
            else:
                perf_summary_json["average_entry_market_cap"] = None
        else:  # No valid trades for this strategy found for JSON metrics
            perf_summary_json["total_pnl_percent"] = 0.0
            perf_summary_json["average_pnl_per_trade_percent"] = 0.0
            perf_summary_json["win_rate_percent"] = 0.0
            perf_summary_json["average_entry_market_cap"] = None

        perf_summary_json["max_consecutive_losses"] = (
            calculate_max_consecutive_losses_for_json(all_pnls_for_json)
        )

        notes_parts = [
            f"Configuration for the best {report_title_prefix} strategy: {base_best_strat_descriptor}."
        ]
        notes_parts.append(
            f"Key filter: Market Cap ${int(min_mc_json):,} - ${int(max_mc_json):,}."
        )

        ts_active_note = False
        if params_for_json["ts_up_activation_percent"] is not None:
            notes_parts.append(
                f"Trailing Stop Up: Activate at {params_for_json['ts_up_activation_percent']:.0f}%, Trail by {params_for_json['ts_up_percentage']:.0f}%."
            )
            ts_active_note = True
        if params_for_json["ts_down_activation_percent"] is not None:
            notes_parts.append(
                f"Trailing Stop Down (Recovery): Activate at {params_for_json['ts_down_activation_percent']:.0f}%, Recover by {params_for_json['ts_down_percentage']:.0f}%."
            )
            ts_active_note = True
        if not ts_active_note:
            notes_parts.append("Trailing stops are disabled.")

        if SCALE_OUT_CONFIG:
            scale_out_info_parts = [
                f"{lvl_pct:.0f}% TP sells {params_for_json['scale_out_sell_percentages'][i]*100:.0f}% of position"
                for i, lvl_pct in enumerate(params_for_json["scale_out_levels_percent"])
            ]
            notes_parts.append(f"Scale-out rules: {'; '.join(scale_out_info_parts)}.")

            sco_events_for_best_strat = best_strat_stats.get(
                "all_sold_via_scale_outs_count", 0
            ) + best_strat_stats.get(
                "scale_out_events_count", 0
            )  # Combine full and partial
            if sco_events_for_best_strat > 0:
                notes_parts.append(
                    f"This strategy had {sco_events_for_best_strat} scale-out related event(s) during backtest."
                )
            else:
                notes_parts.append(
                    "This strategy had 0 scale-out executions in backtest (TP/SL/TimeLimit likely hit first or no scale-out opportunities)."
                )
        else:
            notes_parts.append("No scale-out rules defined.")

        notes_parts.append(
            f"Pre-signal filters (Token Age > {params_for_json['min_token_age_minutes']}m, Pre-Signal M5 Swaps > {params_for_json['min_pre_signal_m5_swaps']}, Pre-Signal M5 Volume > ${params_for_json['min_volume_5m_usd']:,}) are set to base values. Consider optimal values from post-simulation analysis for bot implementation if they show improvement."
        )
        notes_for_sniper_bot_json = " ".join(notes_parts)

        channel_name_for_json = (
            chan if "chan" in locals() and chan else "unknown_channel"
        )
        output_data = {
            "channel_name": channel_name_for_json,
            "strategy_identifier": strategy_identifier_json,
            "parameters": params_for_json,
            "performance_summary_in_channel": perf_summary_json,
            "notes_for_sniper_bot": notes_for_sniper_bot_json,
        }

        safe_chan_name = re.sub(r"[^\w\-_\.]", "_", channel_name_for_json)
        filename = f"best_strategy_{safe_chan_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        try:
            with open(filename, "w", encoding="utf-8") as f:
                json.dump([output_data], f, indent=4)
            print(f"\nSuccessfully saved the best strategy to {filename}")
        except Exception as e:
            print(f"\nError saving the best strategy to JSON: {e}")
            import traceback

            traceback.print_exc()
    else:
        print("\nNo final strategies found to save to JSON.")

    print("\n--- Specifically Top 3 Final Strategies (Concise) ---")
    if (
        final_sorted_strategies and len(final_sorted_strategies) >= 1
    ):  # Changed to >=1 to show at least top 1
        for i, (strat_key_concise, stats_concise) in enumerate(
            final_sorted_strategies[:3]
        ):
            desc_concise = stats_concise.get("name_descriptor", "S")
            final_pf_concise = stats_concise.get(
                "portfolio_balance_usd_evolution", [INITIAL_PORTFOLIO_BALANCE_USD]
            )[-1]
            pf_g_pct_concise = (
                final_pf_concise / INITIAL_PORTFOLIO_BALANCE_USD - 1
            ) * 100
            mc_f_str_concise = ""
            if report_title_prefix == "ROUND 2 Optimized":
                for r2i_concise in top_n_for_round2_for_reporting:
                    if r2i_concise["strategy_key"] == strat_key_concise:
                        mc_f_str_concise = f"(MCF:${r2i_concise['optimal_min_mc']:,.0f}-${r2i_concise['optimal_max_mc']:,.0f})"
                        break

            tp_h_c, sl_h_c, tsu_h_c, tsd_h_c, tls_r_c, sco_all_c, sco_ev_c = (
                stats_concise.get("tp_full_hits", 0),
                stats_concise.get("sl_full_hits", 0),
                stats_concise.get("ts_up_full_hits", 0),
                stats_concise.get("ts_down_full_hits", 0),
                stats_concise.get("time_limit_sells_remaining", 0),
                stats_concise.get("all_sold_via_scale_outs_count", 0),
                stats_concise.get("scale_out_events_count", 0),
            )
            trades_init_c = stats_concise.get("trades_initiated", 0)
            print(
                f"{i+1}. {desc_concise} {mc_f_str_concise} | FinalPf:${final_pf_concise:.2f}({pf_g_pct_concise:+.2f}%) | Tr:{trades_init_c}(TPF:{tp_h_c}/SLF:{sl_h_c}/TSUF:{tsu_h_c}/TSDF:{tsd_h_c}/TLSR:{tls_r_c}/FullScO:{sco_all_c}/ScOEv:{sco_ev_c})"
            )
    else:
        print("No final strategies to report in concise summary.")


if __name__ == "__main__":
    print(
        "--- Telegram Signal Strategy Backtester (Full Suite - Iterative MC, Scale-Outs, Dyn Params, CSV Opt, Plots, Pre-Signal Analysis) ---"
    )
    # Initialize chan to None or some default if it's crucial before input
    chan = None
    try:
        asyncio.run(run_strategy_backtester())
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as e:
        print(f"Unexpected error in main execution: {e}")
        import traceback

        traceback.print_exc()
    finally:
        print("Script finished.")
