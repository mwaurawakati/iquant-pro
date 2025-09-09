# Combined Script v2.3.1 with GMGN Confirmation, Retries, Robust ID, Pump Filter, Scale Out, Market Cap Filter, 5-Min Volume Filter, Pair Age Filter, and Strict No-Track for Filtered
# FIX: Corrected scale-out fraction calculation and ensured TP/SL logic runs on remainder.
# FIX: Re-added find_contract_addresses_in_text function.

import asyncio
import base64
import json
import os
import re
import struct
import time
import traceback
from datetime import datetime, timezone

import aiohttp
import numpy as np
import requests
import websockets
from telethon import TelegramClient, errors, events
from telethon.tl.types import User
from telethon.utils import get_peer_id

# --- Configuration ---
try:
    from settings import (
        HELIUS_API_KEY,
        MORALIS_API_KEY,
        TELEGRAM_API_HASH,
        TELEGRAM_API_ID,
    )
except ImportError:
    print(
        "❌ Error: settings.py not found or incomplete. Create settings.py with API keys and Telegram config."
    )
    exit()

SESSION_NAME = "my_channel_listener"
CHANNELS_CONFIG_FILE = "sniper_config.json"
GMGN_BOT_USERNAME = "@GMGN_sol_bot"

PUMP_SPECIFIC_CONTRACT_ADDRESS_PATTERN = r"\b([1-9A-HJ-NP-Za-km-z]{20,40}pump)\b"

SOL_PRICE_UPDATE_INTERVAL = 200
PRICE_AND_VOLUME_DISPLAY_INTERVAL = 20
DEXSCREENER_FALLBACK_INTERVAL = 1
WS_PRICE_STALE_THRESHOLD = 45

PANIC_SELL_TIMEOUT = (
    30  # Seconds for GMGN to confirm price before panic selling IF price feed is lost
)
MAX_TRADE_DURATION_MINUTES = 60  # This will be used for explicit time limit sells

DEFAULT_BUY_SOL_AMOUNT = 0.05

BUY_CONFIRMATION_TIMEOUT_SECONDS = 8
MAX_BUY_RETRIES = 0

# --- Global Variables ---
TOKEN_DATA = {}
PROCESSED_CONTRACTS_SESSION = set()
METADATA_CACHE = {}
METADATA_CACHE_EXPIRY = 3600

SOL_MINT_ADDRESS = "So11111111111111111111111111111111111111112"
HELIUS_WS_URI = (
    f"wss://rpc.helius.xyz/?api-key={HELIUS_API_KEY}"
    if HELIUS_API_KEY and HELIUS_API_KEY != "YOUR_HELIUS_API_KEY"
    else ""
)
current_sol_usd_price = 100.0
loaded_channels_config = []
gmgn_bot_entity = None

pending_gmgn_buys = {}
pending_gmgn_buys_lock = asyncio.Lock()


# --- UTILS ---
def decode_spl_balance(base64_data: str) -> int:
    try:
        data = base64.b64decode(base64_data)
        return struct.unpack_from("<Q", data, 64)[0]
    except Exception:
        return 0


def timeframe_to_seconds(timeframe_str: str) -> int:
    try:
        num = int(timeframe_str[:-1])
        unit = timeframe_str[-1].lower()
    except ValueError:
        print(f"Error parsing timeframe: {timeframe_str}")
        return 0
    if unit == "m":
        return num * 60
    if unit == "h":
        return num * 3600
    if unit == "s":
        return num
    return 0


def convert_to_usd(
    token_volume_full_units: float | None, price_usd_per_token: float | None
) -> float:
    if (
        price_usd_per_token is None
        or token_volume_full_units is None
        or price_usd_per_token <= 0
    ):
        return 0.0
    return token_volume_full_units * price_usd_per_token


def calculate_volume_change(new_balance: int, old_balance: int) -> int:
    return abs(new_balance - old_balance)


def reset_timeframe_volume(token_mint: str, timeframe: str):
    if token_mint in TOKEN_DATA and "volume_info" in TOKEN_DATA[token_mint]:
        vi = TOKEN_DATA[token_mint]["volume_info"]
        vi["volume_by_timeframes_base_smallest"][timeframe] = 0
        vi["timeframes_last_reset"][timeframe] = time.time()


def find_contract_addresses_in_text(text: str) -> list:  # Made synchronous
    if not text:
        return []
    matches = re.findall(PUMP_SPECIFIC_CONTRACT_ADDRESS_PATTERN, text)
    return list(set(m for m in matches if m != SOL_MINT_ADDRESS))


async def send_gmgn_command(
    client: TelegramClient, command_text: str, token_mint_for_log: str
):
    global gmgn_bot_entity
    if not gmgn_bot_entity:
        try:
            gmgn_bot_entity = await client.get_entity(GMGN_BOT_USERNAME)
            if not isinstance(gmgn_bot_entity, User):
                print(
                    f"❌ {GMGN_BOT_USERNAME} resolved but is not a User type. Type: {type(gmgn_bot_entity)}"
                )
                gmgn_bot_entity = None
        except ValueError:
            print(
                f"❌ Error: Could not find GMGN bot entity '{GMGN_BOT_USERNAME}'. Trading will fail."
            )
            gmgn_bot_entity = None
            return None
        except Exception as e:
            print(f"❌ Error resolving GMGN bot entity '{GMGN_BOT_USERNAME}': {e}")
            gmgn_bot_entity = None
            return None
    if gmgn_bot_entity:
        try:
            message = await client.send_message(gmgn_bot_entity, command_text)
            return message.id
        except errors.rpcerrorlist.UserIsBotError:
            print(
                f"❌ Error: Cannot send message to {GMGN_BOT_USERNAME} (UserIsBotError)."
            )
            return None
        except Exception as e:
            print(
                f"❌ Error sending command to GMGN for {token_mint_for_log[:7]}: {type(e).__name__} - {e}"
            )
    else:
        print(
            f"⚠️ GMGN bot entity not available. Cannot send command for {token_mint_for_log[:7]}."
        )
    return None


# --- Async HTTP Fetchers ---
async def fetch_token_accounts_by_owner_helius_async(
    session: aiohttp.ClientSession, owner_address: str
) -> list:
    if not HELIUS_API_KEY or HELIUS_API_KEY == "YOUR_HELIUS_API_KEY":
        return []
    url = f"https://rpc.helius.xyz/?api-key={HELIUS_API_KEY}"
    body = {
        "jsonrpc": "2.0",
        "id": int(time.time() * 1000),
        "method": "getTokenAccountsByOwner",
        "params": [
            owner_address,
            {"programId": "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"},
            {"encoding": "jsonParsed"},
        ],
    }
    try:
        async with session.post(url, json=body, timeout=15) as response:
            if response.status == 200:
                data = await response.json()
                if "error" in data:
                    print(
                        f"Helius API error (getTokenAccounts for {owner_address[:6]}): {data['error']}"
                    )
                    return []
                return data.get("result", {}).get("value", [])
            return []
    except Exception as e:
        print(
            f"Exception in fetch_token_accounts_by_owner_helius_async for {owner_address[:6]}: {e}"
        )
        return []


async def fetch_pumpswap_pair_address(
    session: aiohttp.ClientSession, token_address: str
) -> str | None:
    if MORALIS_API_KEY and MORALIS_API_KEY != "YOUR_MORALIS_API_KEY":
        moralis_url = (
            f"https://solana-gateway.moralis.io/token/mainnet/{token_address}/pairs"
        )
        moralis_headers = {"Accept": "application/json", "X-API-Key": MORALIS_API_KEY}
        try:
            async with session.get(
                moralis_url, headers=moralis_headers, timeout=10
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    if data and data.get("pairs"):
                        for prio_name, exact_match in [
                            ("PumpSwap", True),
                            ("pump.fun", True),
                            ("pump", True),
                        ]:
                            for pair_info in data["pairs"]:
                                name = pair_info.get("exchangeName", "").lower()
                                if (
                                    (
                                        name == prio_name.lower()
                                        if exact_match
                                        else prio_name.lower() in name
                                    )
                                    and pair_info.get("baseToken") == token_address
                                    and pair_info.get("quoteToken") == SOL_MINT_ADDRESS
                                ):
                                    return pair_info.get("pairAddress")
        except Exception as e_moralis:
            print(
                f"ℹ️ Moralis error fetching pair for {token_address[:7]}: {type(e_moralis).__name__}. Trying Dexscreener."
            )

    dexscreener_url = f"https://api.dexscreener.com/latest/dex/tokens/{token_address}"
    try:
        async with session.get(dexscreener_url, timeout=10) as response:
            if response.status == 200:
                data = await response.json()
                if data and data.get("pairs"):
                    pumpswap_lp, pumpfun_lp, generic_sol_lp = None, None, None
                    for pair in data["pairs"]:
                        if (
                            pair.get("quoteToken", {}).get("address")
                            == SOL_MINT_ADDRESS
                            and pair.get("baseToken", {}).get("address")
                            == token_address
                        ):
                            dex_id, pa = pair.get("dexId", "").lower(), pair.get(
                                "pairAddress"
                            )
                            if dex_id == "pumpswap":
                                pumpswap_lp = pa
                                break
                            elif dex_id == "pump.fun" and not pumpfun_lp:
                                pumpfun_lp = pa
                            elif dex_id == "pump" and not pumpfun_lp:
                                pumpfun_lp = pa
                            elif not generic_sol_lp:
                                generic_sol_lp = pa
                    return pumpswap_lp or pumpfun_lp or generic_sol_lp
    except Exception as e_dex:
        print(
            f"ℹ️ Dexscreener error fetching pair for {token_address[:7]}: {type(e_dex).__name__}"
        )
    print(
        f"⚠️ Could not find any pair address for token {token_address[:7]} via Moralis or Dexscreener /tokens endpoint."
    )
    return None


async def fetch_data_from_dexscreener_pair(
    session: aiohttp.ClientSession, pair_address: str
) -> dict | None:
    dex_url = f"https://api.dexscreener.com/latest/dex/pairs/solana/{pair_address}"
    try:
        async with session.get(dex_url, timeout=15) as response:
            if response.status == 200:
                data = await response.json()
                pair_data = data.get("pair") or (
                    data.get("pairs")[0]
                    if data.get("pairs")
                    and isinstance(data.get("pairs"), list)
                    and len(data.get("pairs")) > 0
                    else None
                )
                if pair_data:
                    result = {}
                    price_usd_str, fdv_str = pair_data.get("priceUsd"), pair_data.get(
                        "fdv"
                    )
                    volume_5m_usd_val = pair_data.get("volume", {}).get("m5")
                    pair_created_at_ms = pair_data.get("pairCreatedAt")

                    if price_usd_str:
                        try:
                            result["price_usd"] = float(price_usd_str)
                        except (ValueError, TypeError):
                            print(
                                f"⚠️ DexScreener (Pair): Could not parse priceUsd '{price_usd_str}' for pair {pair_address[:7]}"
                            )
                    if fdv_str:
                        try:
                            result["market_cap"] = float(fdv_str)
                        except (ValueError, TypeError):
                            print(
                                f"⚠️ DexScreener (Pair): Could not parse fdv '{fdv_str}' for pair {pair_address[:7]}"
                            )
                    if volume_5m_usd_val is not None:
                        try:
                            result["volume_5m_usd"] = float(volume_5m_usd_val)
                        except (ValueError, TypeError):
                            print(
                                f"⚠️ DexScreener (Pair): Could not parse volume_5m_usd '{volume_5m_usd_val}' for pair {pair_address[:7]}"
                            )
                    if pair_created_at_ms is not None:
                        try:
                            result["pair_created_at_unix"] = (
                                int(pair_created_at_ms) // 1000
                            )
                        except (ValueError, TypeError):
                            print(
                                f"⚠️ DexScreener (Pair): Could not parse pairCreatedAt '{pair_created_at_ms}' for pair {pair_address[:7]}"
                            )

                    if result:
                        return result
                    else:
                        print(
                            f"⚠️ DexScreener (Pair): No essential data (price/mc/vol/age) found for pair {pair_address[:7]}."
                        )
                else:
                    print(
                        f"ℹ️ DexScreener (Pair): No pair data returned for pair {pair_address[:7]}."
                    )
            else:
                print(
                    f"⚠️ DexScreener (Pair) API error for {pair_address[:7]} initial data: Status {response.status}, Text: {await response.text()}"
                )
    except asyncio.TimeoutError:
        print(f"⌛️ DexScreener (Pair) request timed out for {pair_address[:7]}.")
    except aiohttp.ClientError as e:
        print(f"🌐 DexScreener (Pair) client error for {pair_address[:7]}: {e}")
    except Exception as e:
        print(
            f"❌ Unexpected error fetching DexScreener (Pair) data for {pair_address[:7]}: {e}"
        )
        traceback.print_exc()
    return None


async def fetch_token_metadata_moralis_async(
    session: aiohttp.ClientSession, token_mint: str
) -> dict:
    cache_key, now = f"metadata_{token_mint}", time.time()
    if cache_key in METADATA_CACHE and METADATA_CACHE[cache_key]["expiry"] > now:
        return METADATA_CACHE[cache_key]["data"]
    default_meta = {"decimals": None, "symbol": "N/A", "name": "N/A"}
    if not MORALIS_API_KEY or MORALIS_API_KEY == "YOUR_MORALIS_API_KEY":
        METADATA_CACHE[cache_key] = {
            "data": default_meta,
            "expiry": now + METADATA_CACHE_EXPIRY,
        }
        return default_meta
    url, headers = (
        f"https://solana-gateway.moralis.io/token/mainnet/{token_mint}/metadata",
        {"X-API-Key": MORALIS_API_KEY, "Accept": "application/json"},
    )
    try:
        async with session.get(url, headers=headers, timeout=10) as response:
            if response.status == 200:
                data = await response.json()
                metadata = {
                    "decimals": (
                        int(data["decimals"])
                        if data.get("decimals") is not None
                        else None
                    ),
                    "symbol": data.get("symbol", "N/A"),
                    "name": data.get("name", "N/A"),
                }
                METADATA_CACHE[cache_key] = {
                    "data": metadata,
                    "expiry": now + METADATA_CACHE_EXPIRY,
                }
                return metadata
    except Exception:
        pass
    METADATA_CACHE[cache_key] = {
        "data": default_meta,
        "expiry": now + METADATA_CACHE_EXPIRY,
    }
    return default_meta


async def update_sol_price_periodically(session: aiohttp.ClientSession):
    global current_sol_usd_price
    while True:
        if not MORALIS_API_KEY or MORALIS_API_KEY == "YOUR_MORALIS_API_KEY":
            await asyncio.sleep(SOL_PRICE_UPDATE_INTERVAL * 10)
            continue
        url, headers = (
            f"https://solana-gateway.moralis.io/token/mainnet/{SOL_MINT_ADDRESS}/price",
            {"X-API-Key": MORALIS_API_KEY, "Accept": "application/json"},
        )
        try:
            response = await asyncio.to_thread(
                requests.get, url, headers=headers, timeout=10
            )
            if response.status_code == 200:
                price = response.json().get("usdPrice")
                if (
                    price is not None
                    and abs(float(price) - current_sol_usd_price) > 0.001
                ):
                    current_sol_usd_price = float(price)
        except Exception as e:
            print(f"Exception updating SOL price: {e}")
        await asyncio.sleep(SOL_PRICE_UPDATE_INTERVAL)


async def calculate_and_store_price_for_token_from_ws(token_mint: str):
    global current_sol_usd_price
    if token_mint not in TOKEN_DATA:
        return
    td, pi = TOKEN_DATA[token_mint], TOKEN_DATA[token_mint].get("pair_info", {})
    base_raw, quote_raw = pi.get("ws_base_balance_raw"), pi.get("ws_quote_balance_raw")
    if base_raw is None or quote_raw is None:
        return
    base_decs, quote_decs = pi.get("base_decimals"), pi.get("quote_decimals")
    if base_decs is None or quote_decs is None:
        td["price_usd"] = None
        return
    if (
        base_raw < 0
        or quote_raw < 0
        or base_raw == 0
        or (quote_raw == 0 and base_raw > 0)
    ):
        td.update({"price_usd": 0.0, "price_last_updated_via_ws": time.time()})
        return
    try:
        adj_base, adj_quote = base_raw / (10 ** int(base_decs)), quote_raw / (
            10 ** int(quote_decs)
        )
        if adj_base <= 1e-18:
            td.update({"price_usd": 0.0, "price_last_updated_via_ws": time.time()})
            return
        price_in_quote = adj_quote / adj_base
        if pi.get("quote_mint") == SOL_MINT_ADDRESS and current_sol_usd_price > 0:
            usd_price = price_in_quote * current_sol_usd_price
            if usd_price is not None and not np.isnan(usd_price) and usd_price >= 0:
                td.update(
                    {
                        "price_usd": float(usd_price),
                        "price_last_updated_via_ws": time.time(),
                    }
                )
            else:
                td.update({"price_usd": None, "price_last_updated_via_ws": time.time()})
        else:
            td.update({"price_usd": None, "price_last_updated_via_ws": time.time()})
    except Exception as e:
        td.update({"price_usd": None, "price_last_updated_via_ws": time.time()})
        print(f"❌ ERROR in WS calc price for {token_mint[:6]}: {e}")


async def fetch_price_dexscreener_periodically_task(
    session: aiohttp.ClientSession, token_mint: str
):
    if token_mint not in TOKEN_DATA:
        return
    td = TOKEN_DATA[token_mint]
    dex_url = f"https://api.dexscreener.com/latest/dex/tokens/{token_mint}"
    stop_conditions = [
        "sold_tp",
        "sold_sl",
        "sold_ts_up",
        "sold_ts_down",
        "sold_time_limit",
        "sold_scale_out_complete",
        "sold_panic_no_price_feed",
        "buy_failed_send_error",
        "buy_failed_gmgn_timeout",
        "not_trading",
        "filtered_no_lp",
        "filtered_pair_data_unavailable",
        "filtered_market_cap",
        "filtered_market_cap_unavailable",
        "filtered_min_volume",
        "filtered_min_volume_unavailable",
        "filtered_pair_age",
    ]
    while token_mint in TOKEN_DATA and td.get("trade_status") not in stop_conditions:
        should_fetch = (
            td.get("ws_failed")
            or (
                time.time() - td.get("price_last_updated_via_ws", 0)
                > WS_PRICE_STALE_THRESHOLD
            )
            or td.get("price_usd") is None
        )
        if should_fetch:
            try:
                async with session.get(dex_url, timeout=10) as response:
                    if response.status == 200:
                        data = await response.json()
                        if data and data.get("pairs"):
                            chosen_pair = next(
                                (
                                    p
                                    for p_type in ["pumpswap", "pump.fun", "pump", None]
                                    for p in data["pairs"]
                                    if p.get("baseToken", {}).get("address")
                                    == token_mint
                                    and p.get("quoteToken", {}).get("address")
                                    == SOL_MINT_ADDRESS
                                    and (
                                        p_type is None
                                        or p.get("dexId", "").lower() == p_type
                                    )
                                ),
                                None,
                            )
                            if (
                                chosen_pair
                                and "priceUsd" in chosen_pair
                                and chosen_pair["priceUsd"] is not None
                            ):
                                try:
                                    td.update(
                                        {
                                            "price_usd": float(chosen_pair["priceUsd"]),
                                            "price_last_updated_via_dexscreener": time.time(),
                                        }
                                    )
                                except (ValueError, TypeError):
                                    pass
            except Exception:
                pass
        if token_mint not in TOKEN_DATA or td.get("trade_status") in stop_conditions:
            break
        await asyncio.sleep(DEXSCREENER_FALLBACK_INTERVAL)
    if (
        token_mint in TOKEN_DATA
        and td.get("tasks", {}).get("dexscreener_fallback_price") is not None
    ):
        task_ref = td["tasks"]["dexscreener_fallback_price"]
        if task_ref.done() or task_ref.cancelled():
            if "tasks" in td:
                td["tasks"]["dexscreener_fallback_price"] = None


async def handle_lp_balance_update_from_ws(
    token_mint: str, account_type: str, raw_balance: int
):
    if token_mint not in TOKEN_DATA:
        return
    td, pi = TOKEN_DATA[token_mint], TOKEN_DATA[token_mint].get("pair_info")
    if not pi:
        return
    updated_account_pk_str, significant_change = None, False
    if account_type == "base":
        if pi.get("ws_base_balance_raw") != raw_balance:
            significant_change = True
        pi["ws_base_balance_raw"], updated_account_pk_str = raw_balance, pi.get(
            "dex_base_token_account"
        )
    elif account_type == "quote":
        if pi.get("ws_quote_balance_raw") != raw_balance:
            significant_change = True
        pi["ws_quote_balance_raw"], updated_account_pk_str = raw_balance, pi.get(
            "dex_quote_token_account"
        )
    else:
        return
    td["last_update_time"] = time.time()
    if significant_change:
        await calculate_and_store_price_for_token_from_ws(token_mint)
        await process_balance_change_for_volume(
            token_mint, updated_account_pk_str, raw_balance, account_type
        )


async def subscribe_to_lp_account_helius(
    http_session: aiohttp.ClientSession,
    lp_token_account_pk: str,
    token_mint: str,
    account_type: str,
):
    if not HELIUS_WS_URI:
        if token_mint in TOKEN_DATA:
            TOKEN_DATA[token_mint].update(
                {"ws_failed": True, "ws_subscriptions_active": False}
            )
            return
    retries, max_retries, delay_seconds = 0, 7, 3
    stop_conditions = [
        "sold_tp",
        "sold_sl",
        "sold_ts_up",
        "sold_ts_down",
        "sold_time_limit",
        "sold_scale_out_complete",
        "sold_panic_no_price_feed",
        "buy_failed_send_error",
        "buy_failed_gmgn_timeout",
        "not_trading",
        "filtered_no_lp",
        "filtered_pair_data_unavailable",
        "filtered_market_cap",
        "filtered_market_cap_unavailable",
        "filtered_min_volume",
        "filtered_min_volume_unavailable",
        "filtered_pair_age",
    ]
    while (
        retries < max_retries
        and token_mint in TOKEN_DATA
        and not TOKEN_DATA[token_mint].get("ws_failed", False)
        and TOKEN_DATA[token_mint].get("trade_status") not in stop_conditions
    ):
        try:
            async with websockets.connect(
                HELIUS_WS_URI,
                open_timeout=20,
                close_timeout=10,
                ping_interval=20,
                ping_timeout=20,
            ) as ws:
                await ws.send(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": int(time.time() * 1000),
                            "method": "accountSubscribe",
                            "params": [
                                lp_token_account_pk,
                                {"encoding": "base64", "commitment": "processed"},
                            ],
                        }
                    )
                )
                try:
                    await asyncio.wait_for(ws.recv(), timeout=10)
                except (asyncio.TimeoutError, Exception):
                    pass
                if token_mint in TOKEN_DATA:
                    TOKEN_DATA[token_mint]["ws_subscriptions_active"] = True
                async for message_raw in ws:
                    if (
                        token_mint not in TOKEN_DATA
                        or TOKEN_DATA[token_mint].get("trade_status") in stop_conditions
                    ):
                        break
                    try:
                        msg_json = json.loads(message_raw)
                        if msg_json.get("method") == "accountNotification":
                            data_list = (
                                msg_json.get("params", {})
                                .get("result", {})
                                .get("value", {})
                                .get("data", [])
                            )
                            if data_list and isinstance(data_list[0], str):
                                await handle_lp_balance_update_from_ws(
                                    token_mint,
                                    account_type,
                                    decode_spl_balance(data_list[0]),
                                )
                    except (json.JSONDecodeError, Exception):
                        pass
            if token_mint in TOKEN_DATA:
                TOKEN_DATA[token_mint]["ws_subscriptions_active"] = False
        except (
            websockets.exceptions.ConnectionClosed,
            asyncio.TimeoutError,
            Exception,
        ):
            if token_mint in TOKEN_DATA:
                TOKEN_DATA[token_mint]["ws_subscriptions_active"] = False
        if (
            token_mint not in TOKEN_DATA
            or TOKEN_DATA[token_mint].get("ws_failed")
            or TOKEN_DATA[token_mint].get("trade_status") in stop_conditions
        ):
            break
        retries += 1
        if retries < max_retries:
            await asyncio.sleep(delay_seconds * (2 ** (retries - 1)))
        else:
            if token_mint in TOKEN_DATA:
                print(
                    f"❌ WS failed permanently for {token_mint[:7]}/{account_type} after {max_retries} retries."
                )
                TOKEN_DATA[token_mint].update(
                    {"ws_failed": True, "ws_subscriptions_active": False}
                )
            break


async def process_balance_change_for_volume(
    token_mint: str,
    updated_account_pubkey_str: str,
    new_amount_smallest_units: int,
    account_type: str,
):
    if token_mint not in TOKEN_DATA:
        return
    td, vi, pi = (
        TOKEN_DATA[token_mint],
        TOKEN_DATA[token_mint].get("volume_info"),
        TOKEN_DATA[token_mint].get("pair_info"),
    )
    if not vi or not pi:
        return
    base_vol_change_tf_smallest = 0
    if (
        updated_account_pubkey_str == pi.get("dex_base_token_account")
        and account_type == "base"
    ):
        vol_chg = calculate_volume_change(
            new_amount_smallest_units, vi["last_base_balance_smallest_units"]
        )
        if vol_chg > 0:
            vi["base_volume_smallest_units"] += vol_chg
            vi["last_base_balance_smallest_units"] = new_amount_smallest_units
            vi["tx_count"] += 1
            base_vol_change_tf_smallest = vol_chg
    elif (
        updated_account_pubkey_str == pi.get("dex_quote_token_account")
        and account_type == "quote"
    ):
        vol_chg = calculate_volume_change(
            new_amount_smallest_units, vi["last_quote_balance_smallest_units"]
        )
        if vol_chg > 0:
            vi["quote_volume_smallest_units"] += vol_chg
            vi["last_quote_balance_smallest_units"] = new_amount_smallest_units
    if base_vol_change_tf_smallest > 0:
        for tf_key in vi["volume_by_timeframes_base_smallest"].keys():
            vi["volume_by_timeframes_base_smallest"][
                tf_key
            ] += base_vol_change_tf_smallest
    now = time.time()
    for tf_str, last_reset in vi["timeframes_last_reset"].items():
        if timeframe_to_seconds(tf_str) > 0 and (
            now - last_reset >= timeframe_to_seconds(tf_str)
        ):
            reset_timeframe_volume(token_mint, tf_str)


def initialize_token_data_structures(token_mint: str, channel_config: dict):
    perform_full_init = token_mint not in TOKEN_DATA or TOKEN_DATA[token_mint].get(
        "ws_failed"
    )
    if perform_full_init:
        first_seen = TOKEN_DATA.get(token_mint, {}).get("first_seen_time", time.time())
        params = channel_config.get("parameters", {})
        scale_out_levels_cfg, scale_out_sells_raw_cfg = params.get(
            "scale_out_levels_percent", []
        ), params.get("scale_out_sell_percentages", [])

        scale_out_sells_decimal_cfg = []
        if all(isinstance(x, (int, float)) for x in scale_out_sells_raw_cfg):
            scale_out_sells_decimal_cfg = [
                p / 100.0 if p > 1.0 else p for p in scale_out_sells_raw_cfg
            ]

        if len(scale_out_levels_cfg) != len(scale_out_sells_decimal_cfg):
            print(
                f"⚠️ Config error for {token_mint[:7]}: scale_out_levels/sell_percentages mismatch. Disabling scale out."
            )
            scale_out_levels_final, scale_out_sells_decimal_final = [], []
        elif scale_out_levels_cfg:  # Ensure not empty before trying to sort/zip
            sorted_scale_out = sorted(
                zip(scale_out_levels_cfg, scale_out_sells_decimal_cfg)
            )
            scale_out_levels_final, scale_out_sells_decimal_final = zip(
                *sorted_scale_out
            )
            scale_out_levels_final = list(scale_out_levels_final)
            scale_out_sells_decimal_final = list(scale_out_sells_decimal_final)
        else:
            scale_out_levels_final, scale_out_sells_decimal_final = [], []

        TOKEN_DATA[token_mint] = {
            "lp_address": None,
            "initial_market_cap": None,
            "initial_volume_5m_usd": None,
            "initial_pair_created_at_unix": None,
            "pair_info": {
                "base_mint": token_mint,
                "base_decimals": None,
                "base_symbol": "N/A",
                "dex_base_token_account": None,
                "ws_base_balance_raw": None,
                "quote_mint": SOL_MINT_ADDRESS,
                "quote_decimals": 9,
                "quote_symbol": "SOL",
                "dex_quote_token_account": None,
                "ws_quote_balance_raw": None,
            },
            "price_usd": None,
            "price_last_updated_via_ws": 0,
            "price_last_updated_via_dexscreener": 0,
            "volume_info": {
                "tx_count": 0,
                "base_volume_smallest_units": 0,
                "quote_volume_smallest_units": 0,
                "last_base_balance_smallest_units": 0,
                "last_quote_balance_smallest_units": 0,
                "volume_by_timeframes_base_smallest": {
                    tf: 0 for tf in ["1m", "5m", "15m"]
                },
                "timeframes_last_reset": {
                    tf: time.time() for tf in ["1m", "5m", "15m"]
                },
            },
            "metadata_fetched": False,
            "lp_info_fetched": False,
            "ws_subscriptions_active": False,
            "ws_failed": False,
            "setup_attempted_time": time.time(),
            "tasks": {
                "base_ws": None,
                "quote_ws": None,
                "dexscreener_fallback_price": None,
                "trade_management": None,
                "price_monitoring": None,
                "panic_sell_task": None,
                "price_monitoring_active_flag": False,
            },
            "last_update_time": 0,
            "first_seen_time": first_seen,
            "origin_channel_name": channel_config.get("channel_name", "Unknown"),
            "origin_channel_resolved_title": channel_config.get(
                "resolved_entity_title", channel_config.get("channel_name", "Unknown")
            ),
            "origin_channel_config": params,
            "trade_params": {
                "bought_price_usd": None,
                "fixed_tp_price_usd": None,
                "initial_sl_price_usd": None,
                "is_ts_up_active": False,
                "ts_up_activation_price_usd": None,
                "ts_up_trail_decimal": None,
                "ts_up_highest_price_since_activation": 0,
                "current_ts_up_stop_price_usd": None,
                "is_ts_down_active": False,
                "ts_down_activation_price_usd": None,
                "ts_down_trail_decimal": None,
                "ts_down_lowest_price_since_activation": float("inf"),
                "current_ts_down_stop_price_usd": None,
                "ts_down_lowest_price_since_buy": float("inf"),  # Added this field
                "scale_out_levels_percent": scale_out_levels_final,
                "scale_out_sell_percentages_decimal": scale_out_sells_decimal_final,
                "scale_out_levels_hit": [False] * len(scale_out_levels_final),
                "total_scaled_out_fraction_of_initial": 0.0,
            },
            "trade_status": "not_trading",
            "buy_initiated_time": None,
            "gmgn_confirmed_sol_cost": None,
            "panic_sell_deadline": None,
            "gmgn_buy_message_id": None,
            "gmgn_sell_message_id": None,
            "buy_sol_amount": params.get("buy_sol_amount", DEFAULT_BUY_SOL_AMOUNT),
            "trade_start_time": None,
        }
        return True
    return False


async def setup_new_token_price_monitoring(
    session: aiohttp.ClientSession, token_mint: str
):
    if token_mint not in TOKEN_DATA:
        return
    td = TOKEN_DATA[token_mint]
    if td.get("tasks", {}).get("price_monitoring_active_flag") and not td.get(
        "ws_failed"
    ):
        return
    td.setdefault("tasks", {})["price_monitoring_active_flag"] = True

    if not td.get("lp_address"):
        td["ws_failed"] = True
    if not td["metadata_fetched"]:
        metadata = await fetch_token_metadata_moralis_async(session, token_mint)
        td["pair_info"].update(
            {
                "base_decimals": metadata.get("decimals", 6),
                "base_symbol": metadata.get("symbol", token_mint[:7]),
            }
        )
        td["metadata_fetched"] = True

    if td["lp_address"] and (
        not td["pair_info"].get("dex_base_token_account")
        or not td["pair_info"].get("dex_quote_token_account")
    ):
        lp_token_accounts = await fetch_token_accounts_by_owner_helius_async(
            session, td["lp_address"]
        )
        found_base, found_quote = False, False
        if lp_token_accounts:
            for acc in lp_token_accounts:
                try:
                    mint, pk = acc.get("account", {}).get("data", {}).get(
                        "parsed", {}
                    ).get("info", {}).get("mint"), acc.get("pubkey")
                    if mint == token_mint:
                        td["pair_info"]["dex_base_token_account"], found_base = pk, True
                    elif mint == SOL_MINT_ADDRESS:
                        td["pair_info"]["dex_quote_token_account"], found_quote = (
                            pk,
                            True,
                        )
                except:
                    pass
        td["lp_info_fetched"] = True
        if not found_base or not found_quote:
            td["ws_failed"] = True

    if td.get("ws_failed"):
        td["tasks"]["price_monitoring_active_flag"] = False
        dex_task = td["tasks"].get("dexscreener_fallback_price")
        if dex_task is None or dex_task.done():
            td["tasks"]["dexscreener_fallback_price"] = asyncio.create_task(
                fetch_price_dexscreener_periodically_task(session, token_mint)
            )
        return

    if not td.get("ws_subscriptions_active"):
        base_acc, quote_acc = td["pair_info"].get("dex_base_token_account"), td[
            "pair_info"
        ].get("dex_quote_token_account")
        if base_acc and quote_acc:
            for task_key in ["base_ws", "quote_ws"]:
                if td["tasks"].get(task_key) and not td["tasks"][task_key].done():
                    td["tasks"][task_key].cancel()
            td["tasks"]["base_ws"] = asyncio.create_task(
                subscribe_to_lp_account_helius(session, base_acc, token_mint, "base")
            )
            td["tasks"]["quote_ws"] = asyncio.create_task(
                subscribe_to_lp_account_helius(session, quote_acc, token_mint, "quote")
            )
        else:
            td["ws_failed"] = True

    dex_task = td["tasks"].get("dexscreener_fallback_price")
    if dex_task is None or dex_task.done():
        td["tasks"]["dexscreener_fallback_price"] = asyncio.create_task(
            fetch_price_dexscreener_periodically_task(session, token_mint)
        )
    td.setdefault("tasks", {})["price_monitoring_active_flag"] = False


async def on_gmgm_bot_message(event):
    global TOKEN_DATA, pending_gmgn_buys, current_sol_usd_price, gmgn_bot_entity
    message_text, sender = event.raw_text, await event.get_sender()
    if not (sender and gmgn_bot_entity and sender.id == gmgn_bot_entity.id):
        return

    match = re.search(
        r"✅ Success\s*\|\s*Cost\s+(?P<sol_cost>[\d.]+|undefined)\s*SOL.*?\|\s*Receive\s+(?P<tokens_received>[\d,.]+|undefined)\s+(?P<token_symbol>[\w$.#]+).*?\b(?P<token_mint>[1-9A-HJ-NP-Za-km-z]{32,44})\b",
        message_text,
        re.DOTALL | re.IGNORECASE,
    )
    if match:
        cost_str, qty_str, sym_gmgn, mint_gmgn = (
            match.group("sol_cost"),
            match.group("tokens_received"),
            match.group("token_symbol").strip(),
            match.group("token_mint").strip(),
        )
        actual_sol_cost, tokens_received = None, None
        try:
            actual_sol_cost = (
                float(cost_str)
                if cost_str and cost_str.lower() != "undefined"
                else None
            )
        except ValueError:
            pass
        try:
            tokens_received = (
                float(qty_str.replace(",", ""))
                if qty_str and qty_str.lower() != "undefined"
                else None
            )
        except ValueError:
            pass

        async with pending_gmgn_buys_lock:
            is_pending = mint_gmgn in pending_gmgn_buys
            if is_pending:
                pending_gmgn_buys.pop(mint_gmgn, None)
            if mint_gmgn in TOKEN_DATA:
                td = TOKEN_DATA[mint_gmgn]
                if is_pending or td.get("trade_status") == "buy_failed_gmgn_timeout":
                    if not is_pending:
                        print(
                            f"    ℹ️ GMGN late confirm for {mint_gmgn[:7]}. Msg ID: {event.message.id}"
                        )
                    td.update(
                        {
                            "trade_status": "monitoring_after_gmgn_confirm",
                            "gmgn_confirmed_sol_cost": actual_sol_cost,
                            "trade_start_time": time.time(),
                        }
                    )

                    bought_price_usd = None
                    if (
                        tokens_received
                        and tokens_received > 0
                        and actual_sol_cost
                        and actual_sol_cost > 0
                        and current_sol_usd_price > 0
                    ):
                        bought_price_usd = (
                            actual_sol_cost * current_sol_usd_price
                        ) / tokens_received
                    elif (
                        td.get("price_usd", 0) > 0
                        and actual_sol_cost
                        and actual_sol_cost > 0
                        and current_sol_usd_price > 0
                    ):
                        tokens_est = (actual_sol_cost * current_sol_usd_price) / td[
                            "price_usd"
                        ]
                        if tokens_est > 0:
                            bought_price_usd = (
                                actual_sol_cost * current_sol_usd_price
                            ) / tokens_est

                    td["trade_params"]["bought_price_usd"] = bought_price_usd

                    if bought_price_usd and bought_price_usd > 0:
                        if "origin_channel_config" not in td:
                            print(
                                f"   ERROR: 'origin_channel_config' missing for {mint_gmgn[:7]}."
                            )
                        else:
                            params = td["origin_channel_config"]
                            tp_pct, sl_pct = params.get(
                                "take_profit_percent", 200.0
                            ), params.get("stop_loss_percent", 50.0)
                            td["trade_params"]["fixed_tp_price_usd"] = (
                                bought_price_usd * (1 + tp_pct / 100.0)
                                if tp_pct
                                else None
                            )
                            td["trade_params"]["initial_sl_price_usd"] = (
                                bought_price_usd * (1 - sl_pct / 100.0)
                                if sl_pct
                                else None
                            )

                            ts_up_act, ts_up_pct = params.get(
                                "ts_up_activation_percent"
                            ), params.get("ts_up_percentage")
                            if ts_up_act is not None and ts_up_pct is not None:
                                td["trade_params"].update(
                                    {
                                        "is_ts_up_active": False,
                                        "ts_up_activation_price_usd": bought_price_usd
                                        * (1 + ts_up_act / 100),
                                        "ts_up_trail_decimal": ts_up_pct / 100,
                                        "current_ts_up_stop_price_usd": td[
                                            "trade_params"
                                        ].get("initial_sl_price_usd", bought_price_usd),
                                        "ts_up_highest_price_since_activation": 0,
                                    }
                                )
                            else:
                                td["trade_params"].update(
                                    {
                                        "is_ts_up_active": False,
                                        "ts_up_activation_price_usd": None,
                                        "ts_up_trail_decimal": None,
                                        "current_ts_up_stop_price_usd": None,
                                    }
                                )

                            ts_down_act, ts_down_pct = params.get(
                                "ts_down_activation_percent"
                            ), params.get("ts_down_percentage")
                            if ts_down_act is not None and ts_down_pct is not None:
                                td["trade_params"].update(
                                    {
                                        "is_ts_down_active": False,
                                        "ts_down_activation_price_usd": bought_price_usd
                                        * (1 - ts_down_act / 100),
                                        "ts_down_trail_decimal": ts_down_pct / 100,
                                        "current_ts_down_stop_price_usd": None,
                                        "ts_down_lowest_price_since_activation": float(
                                            "inf"
                                        ),
                                        "ts_down_lowest_price_since_buy": bought_price_usd,
                                    }
                                )
                            else:
                                td["trade_params"].update(
                                    {
                                        "is_ts_down_active": False,
                                        "ts_down_activation_price_usd": None,
                                        "ts_down_trail_decimal": None,
                                        "current_ts_down_stop_price_usd": None,
                                        "ts_down_lowest_price_since_buy": bought_price_usd,
                                    }
                                )

                    panic_task = td.get("tasks", {}).get("panic_sell_task")
                    if panic_task and not panic_task.done():
                        panic_task.cancel()
                        td["tasks"]["panic_sell_task"] = None
            elif not is_pending:
                print(
                    f"  ℹ️ GMGN confirmed buy for {mint_gmgn[:7]}, not tracked. Msg ID: {event.message.id}"
                )


async def check_pending_gmgn_buys_task(client: TelegramClient):
    global pending_gmgn_buys, TOKEN_DATA
    while True:
        await asyncio.sleep(BUY_CONFIRMATION_TIMEOUT_SECONDS / 4)
        now = time.time()
        async with pending_gmgn_buys_lock:
            to_retry = []
            for mint, details in list(pending_gmgn_buys.items()):
                if now - details["timestamp_sent"] > BUY_CONFIRMATION_TIMEOUT_SECONDS:
                    if details["retries_done"] < MAX_BUY_RETRIES:
                        details["retries_done"] += 1
                        details["timestamp_sent"] = now
                        print(
                            f"⌛️ GMGN Buy {mint[:7]} timeout. Retry {details['retries_done']}/{MAX_BUY_RETRIES}."
                        )
                        to_retry.append(
                            {
                                "token_mint": mint,
                                "sol_amount": details["sol_amount_requested"],
                            }
                        )
                    else:
                        print(
                            f"❌ GMGN Buy {mint[:7]} FAILED after {MAX_BUY_RETRIES+1} attempts."
                        )
                        if mint in TOKEN_DATA:
                            TOKEN_DATA[mint]["trade_status"] = "buy_failed_gmgn_timeout"
                        del pending_gmgn_buys[mint]
        for item in to_retry:
            await send_gmgn_command(
                client,
                f"/buy {item['token_mint']} {item['sol_amount']:.4f}",
                item["token_mint"],
            )


async def manage_token_trade_lifecycle(
    client: TelegramClient, session: aiohttp.ClientSession, token_mint: str
):
    if token_mint not in TOKEN_DATA:
        return
    td = TOKEN_DATA[token_mint]
    print(
        f"🚦 Trade Lifecycle {token_mint[:7]} ({td.get('pair_info',{}).get('base_symbol','?')}) from '{td.get('origin_channel_resolved_title', 'N/A')}'. Status: {td.get('trade_status')}"
    )

    if td["trade_status"] == "pending_buy_initiation":
        print(
            f"🤖 Init GMGN Buy {token_mint[:7]}, Amount: {td['buy_sol_amount']:.4f} SOL"
        )
        async with pending_gmgn_buys_lock:
            pending_gmgn_buys[token_mint] = {
                "sol_amount_requested": td["buy_sol_amount"],
                "timestamp_sent": time.time(),
                "retries_done": 0,
                "channel_config_name": td.get("origin_channel_resolved_title", "N/A"),
            }
        td["gmgn_buy_message_id"] = await send_gmgn_command(
            client, f"/buy {token_mint} {td['buy_sol_amount']:.4f}", token_mint
        )
        if not td["gmgn_buy_message_id"]:
            print(f"❌ Initial Buy FAILED TO SEND for {token_mint[:7]}.")
            td["trade_status"] = "buy_failed_send_error"
            async with pending_gmgn_buys_lock:
                if token_mint in pending_gmgn_buys:
                    del pending_gmgn_buys[token_mint]
            # Cancel all tasks for this token if buy send fails
            for task_key in list(td.get("tasks", {}).keys()):
                task = td.get("tasks", {}).get(task_key)
                if task and not task.done():
                    task.cancel()
                if "tasks" in td and task_key in td["tasks"]:
                    td["tasks"][task_key] = None
            return
        td.update(
            {
                "trade_status": "pending_gmgn_confirmation",
                "buy_initiated_time": time.time(),
                "panic_sell_deadline": time.time() + PANIC_SELL_TIMEOUT,
            }
        )

    stop_conditions = [
        "sold_tp",
        "sold_sl",
        "sold_ts_up",
        "sold_ts_down",
        "sold_time_limit",
        "sold_scale_out_complete",
        "sold_panic_no_price_feed",
        "buy_failed_send_error",
        "buy_failed_gmgn_timeout",
        "filtered_no_lp",
        "filtered_pair_data_unavailable",
        "filtered_market_cap",
        "filtered_market_cap_unavailable",
        "filtered_min_volume",
        "filtered_min_volume_unavailable",
        "filtered_pair_age",
    ]
    max_trade_duration_seconds = (
        td.get("origin_channel_config", {}).get(
            "max_trade_duration_minutes", MAX_TRADE_DURATION_MINUTES
        )
        * 60
    )

    while token_mint in TOKEN_DATA and td.get("trade_status") not in stop_conditions:
        await asyncio.sleep(0.5)
        now, current_price, params = (
            time.time(),
            td.get("price_usd"),
            td.get("trade_params", {}),
        )
        trade_start_time = td.get("trade_start_time")

        if td.get("trade_status") in [
            "monitoring_after_gmgn_confirm",
            "monitoring",
            "all_scale_out_levels_hit",
        ]:  # Include all_scale_out_levels_hit
            if (
                td.get("panic_sell_deadline")
                and now > td.get("panic_sell_deadline")
                and current_price is None
            ):
                print(f"🚨 PANIC SELL {token_mint[:7]} (no price feed initial).")
                td["gmgn_sell_message_id"] = await send_gmgn_command(
                    client, f"/sell {token_mint} 100", token_mint
                )
                td["trade_status"] = "sold_panic_no_price_feed"
                break

            if current_price is not None and params.get("bought_price_usd", 0) > 0:
                if td.get("trade_status") == "monitoring_after_gmgn_confirm":
                    td["trade_status"] = "monitoring"
                bought_price = params["bought_price_usd"]

                if trade_start_time and (
                    now - trade_start_time > max_trade_duration_seconds
                ):
                    current_total_scaled_out_fraction = params.get(
                        "total_scaled_out_fraction_of_initial", 0.0
                    )
                    if current_total_scaled_out_fraction < 0.999:
                        print(f"⏳ TIME LIMIT {token_mint[:7]}. Selling remainder.")
                        td["gmgn_sell_message_id"] = await send_gmgn_command(
                            client, f"/sell {token_mint} 100", token_mint
                        )
                    td["trade_status"] = "sold_time_limit"
                    break

                # TS Up Logic
                ts_up_act, ts_up_trail = params.get(
                    "ts_up_activation_price_usd"
                ), params.get("ts_up_trail_decimal")
                if ts_up_act is not None and ts_up_trail is not None:
                    if not params.get("is_ts_up_active") and current_price >= ts_up_act:
                        params.update(
                            {
                                "is_ts_up_active": True,
                                "ts_up_highest_price_since_activation": current_price,
                                "current_ts_up_stop_price_usd": current_price
                                * (1 - ts_up_trail),
                            }
                        )
                    elif params.get("is_ts_up_active") and current_price > params.get(
                        "ts_up_highest_price_since_activation", 0
                    ):
                        params["ts_up_highest_price_since_activation"] = current_price
                        new_stop = current_price * (1 - ts_up_trail)
                        effective_initial_sl = params.get("initial_sl_price_usd", 0)
                        if new_stop > params.get(
                            "current_ts_up_stop_price_usd", effective_initial_sl
                        ):
                            params["current_ts_up_stop_price_usd"] = new_stop

                # TS Down Logic
                ts_down_act, ts_down_trail = params.get(
                    "ts_down_activation_price_usd"
                ), params.get("ts_down_trail_decimal")
                if current_price < params.get(
                    "ts_down_lowest_price_since_buy", float("inf")
                ):
                    params["ts_down_lowest_price_since_buy"] = current_price
                if ts_down_act is not None and ts_down_trail is not None:
                    if (
                        not params.get("is_ts_down_active")
                        and current_price <= ts_down_act
                    ):
                        params.update(
                            {
                                "is_ts_down_active": True,
                                "ts_down_lowest_price_since_activation": current_price,
                                "current_ts_down_stop_price_usd": current_price
                                * (1 + ts_down_trail),
                            }
                        )
                    elif params.get("is_ts_down_active") and current_price < params.get(
                        "ts_down_lowest_price_since_activation", float("inf")
                    ):
                        params["ts_down_lowest_price_since_activation"] = current_price
                        new_stop = current_price * (1 + ts_down_trail)
                        if (
                            params.get("current_ts_down_stop_price_usd") is None
                            or new_stop < params["current_ts_down_stop_price_usd"]
                        ):
                            params["current_ts_down_stop_price_usd"] = new_stop

                # Scale Out Logic
                levels, sells_decimal, hits = (
                    params.get("scale_out_levels_percent", []),
                    params.get("scale_out_sell_percentages_decimal", []),
                    params.get("scale_out_levels_hit", []),
                )
                current_total_scaled_out_fraction = params.get(
                    "total_scaled_out_fraction_of_initial", 0.0
                )

                if (
                    len(levels) == len(sells_decimal) == len(hits)
                    and current_total_scaled_out_fraction < 0.999
                ):
                    for i in range(len(levels)):
                        if not hits[i] and current_price >= bought_price * (
                            1 + levels[i] / 100.0
                        ):
                            current_remaining_fraction_of_initial = (
                                1.0 - current_total_scaled_out_fraction
                            )
                            if current_remaining_fraction_of_initial <= 0.001:
                                break

                            fraction_to_sell_of_current_remainder = sells_decimal[i]
                            sell_pct_for_gmgn_command = (
                                fraction_to_sell_of_current_remainder * 100.0
                            )
                            fraction_sold_at_this_level_of_initial = (
                                fraction_to_sell_of_current_remainder
                                * current_remaining_fraction_of_initial
                            )

                            if sell_pct_for_gmgn_command > 0.01:
                                print(
                                    f"🔥 SCALE OUT {i+1}/{len(levels)} for {token_mint[:7]} ({td.get('pair_info',{}).get('base_symbol','?')}) at ${current_price:,.8f} (+{(current_price/bought_price-1)*100:.2f}%). Selling {sell_pct_for_gmgn_command:.2f}% of REM."
                                )
                                td["gmgn_sell_message_id"] = await send_gmgn_command(
                                    client,
                                    f"/sell {token_mint} {sell_pct_for_gmgn_command:.2f}",
                                    token_mint,
                                )

                            hits[i] = True
                            params["scale_out_levels_hit"][i] = True
                            current_total_scaled_out_fraction += (
                                fraction_sold_at_this_level_of_initial
                            )
                            params["total_scaled_out_fraction_of_initial"] = (
                                current_total_scaled_out_fraction
                            )

                            if current_total_scaled_out_fraction >= 0.999:
                                print(
                                    f"✅ All initial pos sold via scale-outs for {token_mint[:7]}."
                                )
                                td["trade_status"] = "sold_scale_out_complete"
                                break

                if td.get("trade_status") == "sold_scale_out_complete":
                    break

                # TP/SL Logic for Remainder
                current_total_scaled_out_fraction = params.get(
                    "total_scaled_out_fraction_of_initial", 0.0
                )  # Re-fetch, might have changed
                if current_total_scaled_out_fraction < 0.999:
                    effective_sl = params.get("initial_sl_price_usd")
                    if (
                        params.get("is_ts_up_active")
                        and params.get("current_ts_up_stop_price_usd") is not None
                    ):
                        effective_sl = max(
                            effective_sl or 0, params["current_ts_up_stop_price_usd"]
                        )

                    sell_reason, sell_status = None, None
                    if (
                        params.get("is_ts_up_active")
                        and params.get("current_ts_up_stop_price_usd") is not None
                        and current_price <= params["current_ts_up_stop_price_usd"]
                    ):
                        sell_reason, sell_status = "TS UP HIT", "sold_ts_up"
                    elif (
                        params.get("fixed_tp_price_usd") is not None
                        and current_price >= params["fixed_tp_price_usd"]
                    ):
                        if not params.get("is_ts_up_active") or (
                            params.get("current_ts_up_stop_price_usd") is not None
                            and current_price
                            >= params.get("current_ts_up_stop_price_usd")
                        ):
                            sell_reason, sell_status = "FIXED TP", "sold_tp"
                    elif effective_sl is not None and current_price <= effective_sl:
                        sell_reason = "STOP LOSS HIT"
                        sell_status = (
                            "sold_ts_up"
                            if (
                                params.get("is_ts_up_active")
                                and effective_sl
                                == params.get("current_ts_up_stop_price_usd")
                            )
                            else "sold_sl"
                        )
                    elif (
                        params.get("is_ts_down_active")
                        and params.get("current_ts_down_stop_price_usd") is not None
                        and current_price >= params["current_ts_down_stop_price_usd"]
                    ):
                        sell_reason, sell_status = "TS DOWN RECOVERY", "sold_ts_down"

                    if sell_reason:
                        print(
                            f"💥 {sell_reason} for {token_mint[:7]} ({td.get('pair_info',{}).get('base_symbol','?')}) at ${current_price:,.8f}. Selling remainder."
                        )
                        td["gmgn_sell_message_id"] = await send_gmgn_command(
                            client, f"/sell {token_mint} 100", token_mint
                        )
                        td["trade_status"] = sell_status
                        break
        # End of `if current_price is not None ...` block
    # End of `while` loop

    final_status = td.get("trade_status", "unknown_end")
    if (
        token_mint in TOKEN_DATA
        and final_status not in stop_conditions
        and td.get("trade_params", {}).get("bought_price_usd") is not None
    ):  # Ensure it was a bought trade
        current_total_scaled_out_fraction = td.get("trade_params", {}).get(
            "total_scaled_out_fraction_of_initial", 0.0
        )
        if current_total_scaled_out_fraction < 0.999:
            print(
                f"🔚 Monitoring loop ended for {token_mint[:7]} ({td.get('pair_info',{}).get('base_symbol','?')}) status {final_status}. Selling remainder (likely ws/dex fail or implicit time limit)."
            )
            td["gmgn_sell_message_id"] = await send_gmgn_command(
                client, f"/sell {token_mint} 100", token_mint
            )
            td["trade_status"] = "sold_time_limit"
            final_status = td["trade_status"]

    print(
        f"🏁 Trade Lifecycle {token_mint[:7]} ({td.get('pair_info',{}).get('base_symbol','?')}). Final Status: {final_status.upper()}"
    )
    for task_key in list(td.get("tasks", {}).keys()):
        if task_key == "trade_management":
            continue
        task = td.get("tasks", {}).get(task_key)
        if task and not task.done():
            try:
                task.cancel()
            except asyncio.CancelledError:
                pass
        if "tasks" in td and task_key in td["tasks"]:
            td["tasks"][task_key] = None


async def display_tracked_token_info_periodically():
    global TOKEN_DATA, current_sol_usd_price
    while True:
        await asyncio.sleep(PRICE_AND_VOLUME_DISPLAY_INTERVAL)
        now_dt = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        current_time_unix = int(time.time())
        print(
            f"\n--- Token Dashboard ({now_dt}) --- SOL/USD: ${current_sol_usd_price:,.2f}"
        )
        if not TOKEN_DATA:
            print(
                "  No tokens currently tracked.\n---------------------------------------------------------------------\n"
            )
            continue

        categorized = {
            "active": [],
            "completed": [],
            "filtered_other": [],
            "failed_buy": [],
        }
        for tm, td_disp in TOKEN_DATA.items():
            status = td_disp.get("trade_status", "not_trading")
            if status in [
                "pending_buy_initiation",
                "pending_gmgn_confirmation",
                "monitoring_after_gmgn_confirm",
                "monitoring",
                "all_scale_out_levels_hit",
            ]:
                categorized["active"].append(tm)
            elif status in [
                "sold_tp",
                "sold_sl",
                "sold_ts_up",
                "sold_ts_down",
                "sold_time_limit",
                "sold_scale_out_complete",
                "sold_panic_no_price_feed",
            ]:
                categorized["completed"].append(tm)
            elif status in ["buy_failed_send_error", "buy_failed_gmgn_timeout"]:
                categorized["failed_buy"].append(tm)
            else:
                categorized["filtered_other"].append(tm)

        if categorized["active"]:
            print("\n  🟢 Active Trades/Pending Confirmation:")
        for token_mint in categorized["active"]:
            td, pi, params_disp = (
                TOKEN_DATA[token_mint],
                TOKEN_DATA[token_mint].get("pair_info", {}),
                TOKEN_DATA[token_mint].get("trade_params", {}),
            )
            sym, price, b_price = (
                pi.get("base_symbol", token_mint[:7]),
                td.get("price_usd"),
                params_disp.get("bought_price_usd"),
            )
            price_dsp = f"${price:,.8f}" if price is not None else "N/A"
            bprice_dsp = (
                f"${b_price:,.8f}"
                if b_price is not None
                else (
                    "N/A (GMGN Pend)"
                    if td.get("trade_status") == "pending_gmgn_confirmation"
                    else "N/A"
                )
            )
            pnl = (
                f"({((price-b_price)/b_price*100):+.2f}%)"
                if price and b_price and b_price > 0
                else ""
            )
            status_dsp = td.get("trade_status", "N/A").replace("_", " ").title()
            src_time = max(
                td.get("price_last_updated_via_ws", 0),
                td.get("price_last_updated_via_dexscreener", 0),
            )
            src = (
                "WS"
                if src_time == td.get("price_last_updated_via_ws", 0) and src_time > 0
                else (
                    "Dex"
                    if src_time == td.get("price_last_updated_via_dexscreener", 0)
                    and src_time > 0
                    else "None"
                )
            )
            mc_dsp = (
                f" | InitMC: ${td['initial_market_cap']:,.0f}"
                if td.get("initial_market_cap") is not None
                else ""
            )
            vol_dsp = (
                f" | InitVol5m: ${td['initial_volume_5m_usd']:,.0f}"
                if td.get("initial_volume_5m_usd") is not None
                else ""
            )
            age_dsp = (
                f" | Age: {(current_time_unix - td['initial_pair_created_at_unix'])//60}m{(current_time_unix - td['initial_pair_created_at_unix'])%60}s"
                if td.get("initial_pair_created_at_unix")
                else ""
            )
            total_scaled_out_frac = params_disp.get(
                "total_scaled_out_fraction_of_initial", 0.0
            )
            scaled_info_active = (
                f" (Scaled: {total_scaled_out_frac*100:.1f}% of init)"
                if total_scaled_out_frac > 0.001
                else ""
            )
            print(
                f"    🪙 {sym} ({token_mint[:7]}) | St: {status_dsp}{scaled_info_active}{mc_dsp}{vol_dsp}{age_dsp} | Cur: {price_dsp} {pnl} (Src: {src}) | Buy: {bprice_dsp}"
            )

            if (
                td.get("trade_status")
                in [
                    "monitoring_after_gmgn_confirm",
                    "monitoring",
                    "all_scale_out_levels_hit",
                ]
                and b_price
                and b_price > 0
            ):
                tp, sl = params_disp.get("fixed_tp_price_usd"), params_disp.get(
                    "initial_sl_price_usd"
                )
                tp_sl_str = []
                if tp is not None:
                    tp_sl_str.append(f"FixTP: ${tp:,.8f}")
                if sl is not None:
                    tp_sl_str.append(f"InitSL: ${sl:,.8f}")
                if tp_sl_str:
                    print(f"      {' | '.join(tp_sl_str)}")

                s_levels, s_hit = params_disp.get(
                    "scale_out_levels_percent", []
                ), params_disp.get("scale_out_levels_hit", [])
                if s_levels:
                    print(
                        f"      Scale Out: {' | '.join([f'{("✅" if i < len(s_hit) and s_hit[i] else "◻️")}{s_levels[i]:.0f}%(${b_price*(1+s_levels[i]/100.0):,.8f})' for i in range(len(s_levels))])}"
                    )

                ts_up_act, ts_up_active, ts_up_peak, ts_up_stop = (
                    params_disp.get("ts_up_activation_price_usd"),
                    params_disp.get("is_ts_up_active"),
                    params_disp.get("ts_up_highest_price_since_activation", 0),
                    params_disp.get("current_ts_up_stop_price_usd"),
                )
                if ts_up_act:
                    print(
                        f"      TS Up: {'ACTIVE' if ts_up_active else 'PENDING'} | {'Peak: $'+f'{ts_up_peak:,.8f}, Stop: $'+f'{ts_up_stop:,.8f}' if ts_up_active and ts_up_stop else f'ActAt: ${ts_up_act:,.8f}'}"
                    )

                (
                    ts_down_act,
                    ts_down_active,
                    ts_down_low_act,
                    ts_down_stop,
                    ts_down_low_buy,
                ) = (
                    params_disp.get("ts_down_activation_price_usd"),
                    params_disp.get("is_ts_down_active"),
                    params_disp.get(
                        "ts_down_lowest_price_since_activation", float("inf")
                    ),
                    params_disp.get("current_ts_down_stop_price_usd"),
                    params_disp.get("ts_down_lowest_price_since_buy", float("inf")),
                )
                if ts_down_act:
                    print(
                        f"      TS Down: {'ACTIVE' if ts_down_active else 'PENDING'} | {'Low(Act): $'+f'{ts_down_low_act:,.8f}, RecvStop: $'+f'{ts_down_stop:,.8f}' if ts_down_active and ts_down_stop else f'ActBelow: ${ts_down_act:,.8f}'} (LowBuy: ${ts_down_low_buy:,.8f})"
                    )

        if categorized["completed"]:
            print("\n  ✅ Completed Trades:")
        for token_mint in categorized["completed"]:
            td, pi, params_disp = (
                TOKEN_DATA[token_mint],
                TOKEN_DATA[token_mint].get("pair_info", {}),
                TOKEN_DATA[token_mint].get("trade_params", {}),
            )
            sym, price, b_price = (
                pi.get("base_symbol", token_mint[:7]),
                td.get("price_usd"),
                params_disp.get("bought_price_usd"),
            )
            price_dsp, bprice_dsp = (
                f"${price:,.8f}" if price is not None else "N/A"
            ), (f"${b_price:,.8f}" if b_price is not None else "N/A")
            pnl = (
                f"({((price-b_price)/b_price*100):+.2f}%)"
                if price and b_price and b_price > 0
                else ""
            )
            status_dsp = td.get("trade_status", "N/A").replace("_", " ").title()
            mc_dsp = (
                f" | InitMC: ${td['initial_market_cap']:,.0f}"
                if td.get("initial_market_cap") is not None
                else ""
            )
            vol_dsp = (
                f" | InitVol5m: ${td['initial_volume_5m_usd']:,.0f}"
                if td.get("initial_volume_5m_usd") is not None
                else ""
            )
            age_at_buy_or_proc = td.get(
                "trade_start_time", td.get("setup_attempted_time", current_time_unix)
            )
            age_dsp = (
                f" | PairAgeAtBuy/Proc: {(age_at_buy_or_proc - td['initial_pair_created_at_unix'])//60}m{(age_at_buy_or_proc - td['initial_pair_created_at_unix'])%60}s"
                if td.get("initial_pair_created_at_unix")
                else ""
            )
            total_out_fraction = params_disp.get(
                "total_scaled_out_fraction_of_initial", 0.0
            )
            scaled_info = (
                f" | ScaledOut(Init): {total_out_fraction*100:.2f}%"
                if total_out_fraction > 0.001
                else ""
            )
            print(
                f"    🪙 {sym} ({token_mint[:7]}) | St: {status_dsp}{mc_dsp}{vol_dsp}{age_dsp} | LastPrice: {price_dsp} {pnl} | Buy: {bprice_dsp}{scaled_info}"
            )

        if categorized["filtered_other"]:
            print("\n  🟡 Other (Filtered/Not Trading):")
        for token_mint in categorized["filtered_other"]:
            td, pi = TOKEN_DATA[token_mint], TOKEN_DATA[token_mint].get("pair_info", {})
            sym, price = pi.get("base_symbol", token_mint[:7]), td.get("price_usd")
            price_dsp = f"${price:,.8f}" if price is not None else "N/A"
            status_dsp = td.get("trade_status", "N/A").replace("_", " ").title()
            mc_dsp = (
                f" | InitMC: ${td['initial_market_cap']:,.0f}"
                if td.get("initial_market_cap") is not None
                else " | InitMC: N/A"
            )
            vol_dsp = (
                f" | InitVol5m: ${td['initial_volume_5m_usd']:,.0f}"
                if td.get("initial_volume_5m_usd") is not None
                else " | InitVol5m: N/A"
            )
            age_at_filter = td.get("setup_attempted_time", current_time_unix)
            age_dsp = (
                f" | PairAgeAtFilter: {(age_at_filter - td['initial_pair_created_at_unix'])//60}m{(age_at_filter - td['initial_pair_created_at_unix'])%60}s"
                if td.get("initial_pair_created_at_unix")
                else ""
            )
            print(
                f"    🪙 {sym} ({token_mint[:7]}) | St: {status_dsp}{mc_dsp}{vol_dsp}{age_dsp} | InitPrice: {price_dsp}"
            )

        if categorized["failed_buy"]:
            print("\n  🔴 Failed Buys (During GMGN Phase):")
        for token_mint in categorized["failed_buy"]:
            td, pi = TOKEN_DATA[token_mint], TOKEN_DATA[token_mint].get("pair_info", {})
            sym = pi.get("base_symbol", token_mint[:7])
            status_dsp = td.get("trade_status", "N/A").replace("_", " ").title()
            mc_dsp = (
                f" | InitMC: ${td['initial_market_cap']:,.0f}"
                if td.get("initial_market_cap") is not None
                else ""
            )
            vol_dsp = (
                f" | InitVol5m: ${td['initial_volume_5m_usd']:,.0f}"
                if td.get("initial_volume_5m_usd") is not None
                else ""
            )
            age_at_buy_attempt = td.get("buy_initiated_time", current_time_unix)
            age_dsp = (
                f" | PairAgeAtBuyAttempt: {(age_at_buy_attempt - td['initial_pair_created_at_unix'])//60}m{(age_at_buy_attempt - td['initial_pair_created_at_unix'])%60}s"
                if td.get("initial_pair_created_at_unix")
                else ""
            )
            print(
                f"    🪙 {sym} ({token_mint[:7]}) | St: {status_dsp}{mc_dsp}{vol_dsp}{age_dsp}"
            )
        print("---------------------------------------------------------------------\n")


async def main_combined_app():
    global PROCESSED_CONTRACTS_SESSION, loaded_channels_config, gmgn_bot_entity
    try:
        with open(CHANNELS_CONFIG_FILE, "r") as f:
            loaded_channels_config_raw = json.load(f)
        if not loaded_channels_config_raw:
            print(f"⚠️ {CHANNELS_CONFIG_FILE} empty.")
            return
    except FileNotFoundError:
        print(f"❌ Error: {CHANNELS_CONFIG_FILE} not found.")
        return
    except json.JSONDecodeError:
        print(f"❌ Error: Could not decode {CHANNELS_CONFIG_FILE}.")
        return

    if not all(
        [MORALIS_API_KEY, HELIUS_API_KEY, TELEGRAM_API_ID, TELEGRAM_API_HASH]
    ) or any(
        k == "YOUR_" + k_type
        for k, k_type in [
            (MORALIS_API_KEY, "MORALIS_API_KEY"),
            (HELIUS_API_KEY, "HELIUS_API_KEY"),
        ]
    ):
        print("❌ Critical Error: API keys not properly set in settings.py.")
        return

    async with aiohttp.ClientSession() as http_session:
        bg_tasks = [
            asyncio.create_task(update_sol_price_periodically(http_session)),
            asyncio.create_task(display_tracked_token_info_periodically()),
        ]
        client = TelegramClient(SESSION_NAME, TELEGRAM_API_ID, TELEGRAM_API_HASH)
        try:
            await client.start()
            me = await client.get_me()
            print(f"✅ Telegram: Connected as {me.first_name} ({me.id})")
            try:
                gmgn_bot_entity = await client.get_entity(GMGN_BOT_USERNAME)
                if not isinstance(gmgn_bot_entity, User):
                    print(f"❌ {GMGN_BOT_USERNAME} not User.")
                    gmgn_bot_entity = None
                else:
                    print(
                        f"✅ GMGN Bot '{GMGN_BOT_USERNAME}' resolved. ID: {gmgn_bot_entity.id}"
                    )
                    client.add_event_handler(
                        on_gmgm_bot_message,
                        events.NewMessage(from_users=gmgn_bot_entity.id),
                    )
                    client.add_event_handler(
                        on_gmgm_bot_message,
                        events.MessageEdited(from_users=gmgn_bot_entity.id),
                    )
                    bg_tasks.append(
                        asyncio.create_task(check_pending_gmgn_buys_task(client))
                    )
            except ValueError:
                print(f"❌ Could not find GMGN Bot '{GMGN_BOT_USERNAME}'.")
                gmgn_bot_entity = None
            except Exception as e_gmgn:
                print(f"❌ Error GMGN Bot setup: {e_gmgn}")
                gmgn_bot_entity = None
        except Exception as e:
            print(f"❌ TG connect error: {e}")
            [t.cancel() for t in bg_tasks if t and not t.done()]
            await client.disconnect()
            return

        subscribed_entities, resolved_configs = [], []
        for ch_conf in loaded_channels_config_raw:
            identifier = ch_conf.get("channel_name")
            if not identifier:
                print(f"⚠️ Config item missing 'channel_name': {ch_conf}")
                continue
            try:
                entity = await client.get_entity(identifier)
                ch_conf.update(
                    {
                        "resolved_event_chat_id": get_peer_id(entity),
                        "resolved_entity_title": getattr(entity, "title", identifier),
                    }
                )
                subscribed_entities.append(entity)
                resolved_configs.append(ch_conf)
                print(
                    f"✅ Will listen to: '{ch_conf['resolved_entity_title']}' (ID: {ch_conf['resolved_event_chat_id']})"
                )
            except Exception as e:
                print(
                    f"⚠️ Error resolving '{identifier}': {type(e).__name__} - {e}. Skipping."
                )

        loaded_channels_config = resolved_configs
        if not subscribed_entities:
            print("❌ No channels resolved. Exiting.")
            [t.cancel() for t in bg_tasks if t and not t.done()]
            await client.disconnect()
            return

        @client.on(events.NewMessage(chats=subscribed_entities))
        async def new_message_listener(event):
            current_processing_time_unix = int(time.time())
            message_text, chat_id = event.message.text, event.chat_id
            if not message_text:
                return
            channel_config = next(
                (
                    cfg
                    for cfg in loaded_channels_config
                    if cfg.get("resolved_event_chat_id") == chat_id
                ),
                None,
            )
            if not channel_config:
                return

            # Use the synchronous version of find_contract_addresses_in_text
            found_addresses = find_contract_addresses_in_text(message_text)
            for token_addr in found_addresses:
                if token_addr in PROCESSED_CONTRACTS_SESSION:
                    continue

                print(
                    f"🆕 Token Found: {token_addr} from '{channel_config.get('resolved_entity_title')}'"
                )
                if not initialize_token_data_structures(token_addr, channel_config):
                    if token_addr in TOKEN_DATA and TOKEN_DATA[token_addr].get(
                        "trade_status", ""
                    ).startswith("filtered_"):
                        PROCESSED_CONTRACTS_SESSION.add(token_addr)
                        continue

                td_filter = TOKEN_DATA[token_addr]
                td_filter["setup_attempted_time"] = current_processing_time_unix

                lp_address = await fetch_pumpswap_pair_address(http_session, token_addr)
                if not lp_address:
                    print(f"🚫 {token_addr[:7]} Filtered: No LP.")
                    td_filter["trade_status"] = "filtered_no_lp"
                    PROCESSED_CONTRACTS_SESSION.add(token_addr)
                    continue
                td_filter["lp_address"] = lp_address

                initial_pair_data = await fetch_data_from_dexscreener_pair(
                    http_session, lp_address
                )
                if not initial_pair_data:
                    print(
                        f"🚫 {token_addr[:7]} (LP:{lp_address[:7]}) Filtered: No pair data."
                    )
                    td_filter["trade_status"] = "filtered_pair_data_unavailable"
                    PROCESSED_CONTRACTS_SESSION.add(token_addr)
                    continue

                if initial_pair_data.get("price_usd") is not None:
                    (
                        td_filter["price_usd"],
                        td_filter["price_last_updated_via_dexscreener"],
                    ) = (initial_pair_data["price_usd"], current_processing_time_unix)
                if initial_pair_data.get("market_cap") is not None:
                    td_filter["initial_market_cap"] = initial_pair_data["market_cap"]
                if initial_pair_data.get("volume_5m_usd") is not None:
                    td_filter["initial_volume_5m_usd"] = initial_pair_data[
                        "volume_5m_usd"
                    ]
                if initial_pair_data.get("pair_created_at_unix") is not None:
                    td_filter["initial_pair_created_at_unix"] = initial_pair_data[
                        "pair_created_at_unix"
                    ]

                params_cfg = channel_config.get("parameters", {})
                min_mcap_cfg, max_mcap_cfg = params_cfg.get(
                    "min_marketcap"
                ), params_cfg.get("max_marketcap")
                min_vol_cfg = params_cfg.get(
                    "min_volume_5m_usd", params_cfg.get("min_volume")
                )
                min_token_age_minutes_cfg = params_cfg.get("min_token_age_minutes")

                pair_created_at = td_filter.get("initial_pair_created_at_unix")
                if (
                    min_token_age_minutes_cfg is not None
                    and min_token_age_minutes_cfg > 0
                ):
                    if pair_created_at is None:
                        print(f"🚫 {token_addr[:7]} Filtered: Pair age unavail.")
                        td_filter["trade_status"] = "filtered_pair_age_unavailable"
                        PROCESSED_CONTRACTS_SESSION.add(token_addr)
                        continue
                    pair_age_minutes = (
                        current_processing_time_unix - pair_created_at
                    ) / 60.0
                    if pair_age_minutes < float(min_token_age_minutes_cfg):
                        print(
                            f"🚫 {token_addr[:7]} Filtered: Pair age {pair_age_minutes:.2f}m < Min {float(min_token_age_minutes_cfg):.2f}m."
                        )
                        td_filter["trade_status"] = "filtered_pair_age"
                        PROCESSED_CONTRACTS_SESSION.add(token_addr)
                        continue
                    print(
                        f"✅ {token_addr[:7]} Pair age {pair_age_minutes:.2f}m passed."
                    )

                current_mcap = td_filter.get("initial_market_cap")
                if min_mcap_cfg is not None or max_mcap_cfg is not None:
                    if current_mcap is None:
                        print(f"🚫 {token_addr[:7]} Filtered: MC unavail.")
                        td_filter["trade_status"] = "filtered_market_cap_unavailable"
                        PROCESSED_CONTRACTS_SESSION.add(token_addr)
                        continue
                    min_mcap_val, max_mcap_val = (
                        float(min_mcap_cfg) if min_mcap_cfg is not None else None
                    ), (float(max_mcap_cfg) if max_mcap_cfg is not None else None)
                    if (min_mcap_val is not None and current_mcap < min_mcap_val) or (
                        max_mcap_val is not None and current_mcap > max_mcap_val
                    ):
                        reason = (
                            (
                                f"< Min ${min_mcap_val:,.0f}"
                                if (
                                    min_mcap_val is not None
                                    and current_mcap < min_mcap_val
                                )
                                else ""
                            )
                            + (
                                " and "
                                if (
                                    min_mcap_val is not None
                                    and current_mcap < min_mcap_val
                                )
                                and (
                                    max_mcap_val is not None
                                    and current_mcap > max_mcap_val
                                )
                                else ""
                            )
                            + (
                                f"> Max ${max_mcap_val:,.0f}"
                                if (
                                    max_mcap_val is not None
                                    and current_mcap > max_mcap_val
                                )
                                else ""
                            )
                        )
                        if (
                            not reason
                            and min_mcap_val is not None
                            and max_mcap_val is not None
                        ):
                            reason = (
                                f"not within ${min_mcap_val:,.0f}-${max_mcap_val:,.0f}"
                            )
                        print(
                            f"🚫 {token_addr[:7]} Filtered: MC ${current_mcap:,.0f} {reason}."
                        )
                        td_filter["trade_status"] = "filtered_market_cap"
                        PROCESSED_CONTRACTS_SESSION.add(token_addr)
                        continue
                    print(f"✅ {token_addr[:7]} MC ${current_mcap:,.0f} passed.")

                current_vol_5m = td_filter.get("initial_volume_5m_usd")
                if min_vol_cfg is not None and min_vol_cfg > 0:
                    if current_vol_5m is None:
                        print(f"🚫 {token_addr[:7]} Filtered: Vol5m unavail.")
                        td_filter["trade_status"] = "filtered_min_volume_unavailable"
                        PROCESSED_CONTRACTS_SESSION.add(token_addr)
                        continue
                    if current_vol_5m < float(min_vol_cfg):
                        print(
                            f"🚫 {token_addr[:7]} Filtered: Vol5m ${current_vol_5m:,.0f} < Min ${float(min_vol_cfg):,.0f}."
                        )
                        td_filter["trade_status"] = "filtered_min_volume"
                        PROCESSED_CONTRACTS_SESSION.add(token_addr)
                        continue
                    print(f"✅ {token_addr[:7]} Vol5m ${current_vol_5m:,.0f} passed.")

                PROCESSED_CONTRACTS_SESSION.add(token_addr)
                td_filter["trade_status"] = "pending_buy_initiation"
                print(f"✅ {token_addr[:7]} passed filters. Initiating buy.")

                task_pm = td_filter["tasks"].get("price_monitoring")
                if task_pm is None or task_pm.done() or td_filter.get("ws_failed"):
                    if task_pm and not task_pm.done():
                        task_pm.cancel()
                    td_filter["tasks"]["price_monitoring"] = asyncio.create_task(
                        setup_new_token_price_monitoring(http_session, token_addr)
                    )

                task_tm = td_filter["tasks"].get("trade_management")
                if task_tm is None or task_tm.done():
                    td_filter["tasks"]["trade_management"] = asyncio.create_task(
                        manage_token_trade_lifecycle(client, http_session, token_addr)
                    )

        print(f"\n👂 Listening in {len(subscribed_entities)} channels. Ctrl+C to stop.")
        try:
            await client.run_until_disconnected()
        except KeyboardInterrupt:
            print("\nℹ️ KeyboardInterrupt. Shutting down...")
        except asyncio.CancelledError:
            print("\nℹ️ Main task cancelled. Shutting down...")
        except Exception as e:
            print(f"\n❌ Exception in main TG client loop: {e}")
            traceback.print_exc()
        finally:
            print("🔌 Shutting down tasks & client...")
            active_tasks = [
                t
                for t in asyncio.all_tasks()
                if t is not asyncio.current_task() and not t.done()
            ]
            if active_tasks:
                print(f"Cancelling {len(active_tasks)} tasks...")
                [t.cancel() for t in active_tasks]
                await asyncio.gather(*active_tasks, return_exceptions=True)
            if client.is_connected():
                await client.disconnect()
            print("👋 Application shut down.")


if __name__ == "__main__":
    try:
        asyncio.run(main_combined_app())
    except KeyboardInterrupt:
        print("Program interrupted. Exiting.")
    except Exception as e:
        print(f"Unhandled exception: {e}")
        traceback.print_exc()
