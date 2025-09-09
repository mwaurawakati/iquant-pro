import asyncio
import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal, getcontext

import aiohttp
import requests
import websockets

from settings import HELIUS_API_KEY, MORALIS_API_KEY

# --- Configuration ---

PUMP_FUN_PROGRAM_ID = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P"

# !!! CRITICAL: This index needs to be verified for your specific transaction structures !!!
PUMP_FUN_MIGRATE_POOL_ACCOUNT_INDEX = 9

RAYDIUM_LP_V4_PROGRAM_ID = "675kPX9MHTjS2zt1qfr1NYHuzeLXfQM9H24wFSUt1Mp8"  # Not strictly needed if using fixed index
WSOL_MINT = "So11111111111111111111111111111111111111112"

# API Endpoints
MORALIS_SWAP_API_URL_TEMPLATE = (
    "https://solana-gateway.moralis.io/account/mainnet/{walletAddress}/swaps"
)
HELIUS_RPC_URL = f"https://mainnet.helius-rpc.com/?api-key={HELIUS_API_KEY}"
HELIUS_API_URL_V0 = f"https://api.helius.xyz/v0"

# Check Thresholds
MAX_INSIDERS_ALLOWED = 4
MAX_SIMILAR_CREATION_WALLETS_ALLOWED = 3
SIMILAR_CREATION_WINDOW_HOURS = 48

# Top Holder Concentration Check Thresholds
CONCENTRATION_CHECK_REFERENCE_TOTAL_SUPPLY_UI = Decimal(
    "50000000"
)  # 50 Million tokens as reference supply
CONCENTRATION_CHECK_PERCENTAGE_LIMIT = Decimal("1.0")  # 5%
CONCENTRATION_CHECK_TOP_N_HOLDERS = 1  # CHANGED: Check only the top 1 non-LP holder


getcontext().prec = 50
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    stream=sys.stdout,
)

# --- Helper Functions ---


def sync_api_request(
    url,
    method="get",
    json_payload=None,
    params=None,
    headers=None,
    timeout=20,
    is_jsonrpc=False,
):
    try:
        if is_jsonrpc:
            response = requests.post(
                url, json=json_payload, headers=headers, timeout=timeout
            )
        elif method.lower() == "get":
            response = requests.get(
                url, headers=headers, params=params, timeout=timeout
            )
        elif method.lower() == "post":
            response = requests.post(
                url, json=json_payload, headers=headers, params=params, timeout=timeout
            )
        else:
            logging.error(f"Unsupported sync_api_request method: {method}")
            return None
        response.raise_for_status()
        try:
            data = response.json()
        except json.JSONDecodeError:
            logging.error(
                f"JSON decode error from {url}. Response: {response.text[:200]}..."
            )
            return None
        if is_jsonrpc and "error" in data:
            logging.error(f"JSON-RPC error from {url}: {data['error']}")
            return None
        return data
    except requests.exceptions.HTTPError as http_err:
        logging.error(
            f"HTTPError {http_err.response.status_code} for {url}: {http_err}"
        )
        if http_err.response.status_code == 429:
            logging.warning(">>> Rate limit hit (429).")
    except requests.exceptions.RequestException as e:
        logging.error(f"RequestException for {url}: {e}")
    except Exception as e:
        logging.error(f"Generic Exception for {url}: {e}")
    return None


# --- Helius Specific Sync Helpers ---


def sync_helius_rpc_request(method, params):
    payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    data_result = sync_api_request(
        HELIUS_RPC_URL, method="post", json_payload=payload, is_jsonrpc=True
    )
    return data_result.get("result") if data_result else None


def get_token_metadata_sync(token_mint):
    payload = {
        "jsonrpc": "2.0",
        "id": "helius-das-getAsset-sync",
        "method": "getAsset",
        "params": {"id": token_mint},
    }
    data = sync_api_request(
        HELIUS_RPC_URL, method="post", json_payload=payload, timeout=10, is_jsonrpc=True
    )
    if data and data.get("result") and data["result"].get("token_info"):
        result = data["result"]
        return {
            "decimals": result["token_info"]["decimals"],
            "symbol": result.get("content", {})
            .get("metadata", {})
            .get("symbol", "N/A"),
        }
    logging.warning(
        f"[Check] Could not fetch/parse token metadata for {token_mint} from Helius."
    )
    return None


def get_top_token_holders_sync(token_mint, limit=10):
    logging.info(f"[Check] Fetching top {limit} holders for {token_mint} (Helius)...")
    largest_accounts_data = sync_helius_rpc_request(
        "getTokenLargestAccounts", [token_mint]
    )
    if not largest_accounts_data or not largest_accounts_data.get("value"):
        logging.warning(
            f"[Check] Could not fetch largest token accounts for {token_mint}."
        )
        return []
    holders = []
    for i, acc_info in enumerate(largest_accounts_data["value"][:limit]):
        if i > 0:
            time.sleep(0.2)
        token_account_address = acc_info.get("address")
        balance_ui_str = acc_info.get("uiAmountString", "0")
        decimals = int(acc_info.get("decimals", 0))
        if not token_account_address or decimals is None:
            logging.warning(
                f"[Check] Skipping token account due to missing address/decimals: {acc_info}"
            )
            continue
        try:
            balance_ui = Decimal(balance_ui_str)
            balance_raw = balance_ui * (Decimal(10) ** decimals)
        except Exception as e:
            logging.warning(
                f"[Check] Error parsing balance/decimals for {token_account_address}: {e}"
            )
            continue

        account_data_result = sync_helius_rpc_request(
            "getAccountInfo", [token_account_address, {"encoding": "jsonParsed"}]
        )
        owner_address = None
        if account_data_result and account_data_result.get("value", {}).get(
            "data", {}
        ).get("parsed", {}).get("info", {}).get("owner"):
            owner_address = account_data_result["value"]["data"]["parsed"]["info"][
                "owner"
            ]
        if owner_address:
            holders.append(
                {
                    "owner": owner_address,
                    "balance_raw": balance_raw,
                    "decimals": decimals,
                }
            )
        else:
            logging.warning(
                f"[Check] Could not get owner for token account {token_account_address}. Skipping."
            )
    return holders


# --- Moralis Specific Sync Helpers ---


def sync_moralis_api_request(
    wallet_address,
    target_token_address=None,
    page_limit=100,
    cursor=None,
    order="ASC",
    transaction_types="buy",
):
    url = MORALIS_SWAP_API_URL_TEMPLATE.format(walletAddress=wallet_address)
    headers = {"accept": "application/json", "X-API-Key": MORALIS_API_KEY}
    params = {"limit": page_limit, "order": order}
    if target_token_address:
        params["tokenAddress"] = target_token_address
    if transaction_types is not None:
        params["transactionTypes"] = transaction_types
    if cursor:
        params["cursor"] = cursor
    return sync_api_request(url, method="get", params=params, headers=headers)


def get_total_bought_from_moralis_sync(
    wallet_address, target_token_mint, token_decimals
):
    logging.info(
        f"[Check] Moralis (Buys): Wallet {wallet_address[:6]}, Querying for Token {target_token_mint[:6]}..."
    )
    total_bought_atomic = Decimal(0)
    cursor, pages_fetched, max_pages = (
        None,
        0,
        10,
    )
    while pages_fetched < max_pages:
        pages_fetched += 1
        if pages_fetched > 1:
            time.sleep(0.6)
        response_data = sync_moralis_api_request(
            wallet_address,
            target_token_address=target_token_mint,
            cursor=cursor,
            order="ASC",
            transaction_types="buy",
        )
        if not response_data or "result" not in response_data:
            break
        swaps = response_data["result"]
        if not swaps:
            break
        logging.debug(
            f"[Check]   Moralis page {pages_fetched} for {wallet_address[:6]} (token {target_token_mint[:6]}) returned {len(swaps)} swaps."
        )
        for swap in swaps:
            bought_info = swap.get("bought", {})
            if bought_info.get("address") == target_token_mint:
                amount_str = bought_info.get("amount")
                if amount_str:
                    try:
                        bought_amount_ui = Decimal(amount_str)
                        total_bought_atomic += bought_amount_ui * (
                            Decimal(10) ** token_decimals
                        )
                        logging.debug(
                            f"[Check]     + {bought_amount_ui} {target_token_mint[:6]} (tx: {swap.get('transactionHash', '')[:10]}) on {swap.get('exchangeName')}"
                        )
                    except Exception as e:
                        logging.warning(
                            f"[Check] Moralis: Error processing buy amount '{amount_str}' tx {swap.get('transactionHash')}: {e}"
                        )
        cursor = response_data.get("cursor")
        if not cursor:
            break
    return total_bought_atomic


def get_wallet_first_swap_timestamp_moralis(wallet_address):
    response_data = sync_moralis_api_request(
        wallet_address,
        target_token_address=None,
        page_limit=1,
        order="ASC",
        transaction_types=None,
    )
    if (
        response_data
        and response_data.get("result")
        and len(response_data["result"]) > 0
    ):
        timestamp_str = response_data["result"][0].get("blockTimestamp")
        if timestamp_str:
            try:
                return datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
            except ValueError:
                logging.warning(
                    f"[Check] Moralis: Bad timestamp '{timestamp_str}' for wallet {wallet_address[:6]}."
                )
    return None


# --- Main Safety Check Orchestrator ---


def perform_safety_checks(token_address_to_check, pool_address_to_exclude=None):
    logging.info(
        f"\n--- [Check] Starting safety checks for token: {token_address_to_check} ---"
    )
    if pool_address_to_exclude:
        logging.info(
            f"[Check] LP Address to exclude from concentration: {pool_address_to_exclude}"
        )

    token_meta = get_token_metadata_sync(token_address_to_check)
    if not token_meta or "decimals" not in token_meta:
        logging.warning(f"[Check] No metadata for {token_address_to_check}. Skipping.")
        return False
    target_token_decimals, target_token_symbol = (
        token_meta["decimals"],
        token_meta["symbol"],
    )
    logging.info(
        f"[Check] Token: {target_token_symbol} ({token_address_to_check}), Decimals: {target_token_decimals}"
    )
    logging.info(
        "[Check] Note: Moralis Swap API data used. Accuracy depends on Moralis indexing coverage (incl. Pump.fun)."
    )

    top_holders_raw = get_top_token_holders_sync(token_address_to_check, limit=10)
    if not top_holders_raw:
        logging.warning(
            f"[Check] No holders for {token_address_to_check}. Assuming PASS for concentration, other checks may proceed."
        )

    # --- Top Holder Concentration Check (excluding LP) ---
    logging.info(
        f"[Check] Top Holder Concentration Check for {target_token_symbol} (checking top 1 non-LP holder)..."
    )
    max_allowed_tokens_ui = (
        CONCENTRATION_CHECK_REFERENCE_TOTAL_SUPPLY_UI
        * CONCENTRATION_CHECK_PERCENTAGE_LIMIT
    )
    max_allowed_tokens_atomic = max_allowed_tokens_ui * (
        Decimal(10) ** target_token_decimals
    )

    logging.info(
        f"[Check]   Max allowed for the top non-LP holder: "  # UPDATED LOG
        f"{max_allowed_tokens_ui} tokens (UI) based on {CONCENTRATION_CHECK_PERCENTAGE_LIMIT*100:.0f}% of "
        f"{CONCENTRATION_CHECK_REFERENCE_TOTAL_SUPPLY_UI} (UI) reference supply."
    )

    relevant_holders_for_concentration = []
    if top_holders_raw:
        if pool_address_to_exclude:
            relevant_holders_for_concentration = [
                h for h in top_holders_raw if h["owner"] != pool_address_to_exclude
            ]
            if len(relevant_holders_for_concentration) < len(top_holders_raw):
                logging.info(
                    f"[Check]   Excluded LP {pool_address_to_exclude[:6]}... from concentration analysis."
                )
        else:
            relevant_holders_for_concentration = top_holders_raw

    passed_concentration_check = True
    if not relevant_holders_for_concentration:
        logging.info(
            f"[Check]   No non-LP holders found for concentration check. Passing by default."
        )
    else:
        # We only care about the single largest non-LP holder now
        top_non_lp_holder = relevant_holders_for_concentration[0]
        logging.info(
            f"[Check]   Analyzing top non-LP holder: {top_non_lp_holder['owner'][:6]}..."
        )  # UPDATED LOG

        holder_balance_atomic = top_non_lp_holder["balance_raw"]

        if holder_balance_atomic > max_allowed_tokens_atomic:
            holder_balance_ui = holder_balance_atomic / (
                Decimal(10) ** target_token_decimals
            )
            percentage_of_reference_supply = (
                holder_balance_ui / CONCENTRATION_CHECK_REFERENCE_TOTAL_SUPPLY_UI
            ) * Decimal(100)

            logging.warning(
                f"[Check] !!! Token {target_token_symbol} FAILED Top Holder Concentration check !!!"
            )
            logging.warning(
                f"[Check]   Top non-LP Holder ({top_non_lp_holder['owner'][:6]}...) owns {holder_balance_ui} tokens (UI), "
                f"which is {percentage_of_reference_supply:.2f}% of the {CONCENTRATION_CHECK_REFERENCE_TOTAL_SUPPLY_UI} (UI) reference supply."
            )
            logging.warning(
                f"[Check]   This exceeds the allowed {max_allowed_tokens_ui} tokens (UI)."
            )
            passed_concentration_check = False
            return False

    if passed_concentration_check:
        logging.info(
            f"[Check] Token {target_token_symbol} PASSED Top Holder Concentration check."
        )

    # --- Fresh Wallet Check (uses original top_holders_raw list) ---
    logging.info(f"[Check] Fresh Wallet Check for {target_token_symbol}...")
    holder_first_swap_timestamps = []
    if top_holders_raw:
        for i, holder_info in enumerate(top_holders_raw):
            if i > 0:
                time.sleep(0.3)
            timestamp = get_wallet_first_swap_timestamp_moralis(holder_info["owner"])
            if timestamp:
                holder_first_swap_timestamps.append(timestamp)

    if not holder_first_swap_timestamps:
        logging.warning(
            f"[Check] No first swap timestamps via Moralis for top {len(top_holders_raw) if top_holders_raw else 0} holders. Fresh Wallet check inconclusive (PASSING by default)."
        )
    else:
        holder_first_swap_timestamps.sort()
        max_similar_in_window, window_delta = 0, timedelta(
            hours=SIMILAR_CREATION_WINDOW_HOURS
        )
        for i in range(len(holder_first_swap_timestamps)):
            count_this_window = 0
            window_end_time = holder_first_swap_timestamps[i] + window_delta
            for j in range(i, len(holder_first_swap_timestamps)):
                if holder_first_swap_timestamps[j] <= window_end_time:
                    count_this_window += 1
                else:
                    break
            if count_this_window > max_similar_in_window:
                max_similar_in_window = count_this_window
        logging.info(
            f"[Check] Fresh Wallet: Max wallets with first swap in a {SIMILAR_CREATION_WINDOW_HOURS}hr window: {max_similar_in_window}"
        )
        if max_similar_in_window > MAX_SIMILAR_CREATION_WALLETS_ALLOWED:
            logging.warning(
                f"[Check] Token {target_token_symbol} FAILED Fresh Wallet check ({max_similar_in_window} > {MAX_SIMILAR_CREATION_WALLETS_ALLOWED})."
            )
            return False
        logging.info(f"[Check] Token {target_token_symbol} PASSED Fresh Wallet check.")

    # --- Insider Check (uses original top_holders_raw list) ---
    logging.info(f"[Check] Insider Check for {target_token_symbol}...")
    insider_count = 0
    if top_holders_raw:
        for i, holder_info in enumerate(top_holders_raw):
            holder_addr, current_bal_atomic = (
                holder_info["owner"],
                holder_info["balance_raw"],
            )
            if pool_address_to_exclude and holder_addr == pool_address_to_exclude:
                logging.info(
                    f"[Check] Insider: Skipping known LP address {holder_addr[:6]}... for insider analysis."
                )
                continue

            logging.info(
                f"[Check] Insider: Analyzing Holder #{i+1}: {holder_addr[:6]}..."  # This log refers to index in top_holders_raw
            )
            if i > 0:
                time.sleep(0.5)
            bought_atomic_moralis = get_total_bought_from_moralis_sync(
                holder_addr, token_address_to_check, target_token_decimals
            )
            current_bal_ui = current_bal_atomic / (Decimal(10) ** target_token_decimals)
            bought_ui_moralis = bought_atomic_moralis / (
                Decimal(10) ** target_token_decimals
            )
            logging.info(
                f"[Check]   Wallet {holder_addr[:6]}: Balance UI {current_bal_ui:.{target_token_decimals}f}, Moralis Bought UI {bought_ui_moralis:.{target_token_decimals}f} (Token: {token_address_to_check[:6]})"
            )
            if current_bal_atomic > bought_atomic_moralis:
                excess_atomic = current_bal_atomic - bought_atomic_moralis
                tolerance_atomic = Decimal("0.000001") * (
                    Decimal(10) ** target_token_decimals
                )
                if excess_atomic > tolerance_atomic:
                    excess_ui = excess_atomic / (Decimal(10) ** target_token_decimals)
                    logging.warning(
                        f"[Check] !!! Potential Insider Wallet !!! {holder_addr} for {target_token_symbol}"
                    )
                    logging.warning(
                        f"[Check]   Excess UI: {excess_ui:.{target_token_decimals}f} (using Moralis buys for token {token_address_to_check[:6]})"
                    )
                    insider_count += 1
    logging.info(
        f"[Check] Insider Check for {target_token_symbol}: Found {insider_count} potential insider(s) based on Moralis data for token ID '{token_address_to_check[:6]}'."
    )
    if insider_count > MAX_INSIDERS_ALLOWED:
        logging.warning(
            f"[Check] Token {target_token_symbol} FAILED Insider check ({insider_count} > {MAX_INSIDERS_ALLOWED})."
        )
        return False
    logging.info(f"[Check] Token {target_token_symbol} PASSED Insider check.")
    logging.info(
        f"--- [Check] Token {target_token_symbol} ({token_address_to_check[:6]}) PASSED ALL SAFETY CHECKS. ---"
    )
    return True


# --- WebSocket and Main Application Logic ---
# (NO CHANGES BELOW THIS LINE from the previous version where pool extraction was working)


def save_token_info_to_file(token_address, pool_address):
    if not token_address or not pool_address:
        logging.warning(
            f"Incomplete info to save: Token={token_address}, Pool={pool_address}."
        )
        return
    try:
        with open("graduated_tokens.txt", "a") as f:
            f.write(f"token : {token_address}\npool : {pool_address}\n\n")
        logging.info(f"Saved to file: Token={token_address}, Pool={pool_address}")
    except IOError as e:
        logging.error(f"Failed to save ({token_address}, {pool_address}): {e}")


async def fetch_parsed_transaction_details(
    signature: str, session: aiohttp.ClientSession
):
    url = f"{HELIUS_API_URL_V0}/transactions/?api-key={HELIUS_API_KEY}"
    payload = {"transactions": [signature]}
    logging.debug(f"Fetching tx details: {signature}")
    try:
        async with session.post(
            url, json=payload, timeout=aiohttp.ClientTimeout(total=15)
        ) as resp:
            if resp.status == 200:
                data = await resp.json()
                if data and isinstance(data, list) and len(data) > 0:
                    return data[0]
                logging.warning(f"Helius no data/bad format for {signature}: {data}")
            else:
                logging.error(
                    f"Helius API error {resp.status} for {signature}: {await resp.text()}"
                )
    except Exception as e:
        logging.error(f"Exception fetching {signature}: {type(e).__name__} - {e}")
    return None


def extract_migrated_mint(parsed_tx_data):
    if not parsed_tx_data or not isinstance(parsed_tx_data, dict):
        logging.error("[Mint Extract] Invalid or empty parsed_tx_data.")
        return None
    sig_for_log = parsed_tx_data.get("signature", "N/A")[:10]
    logging.debug(f"[Mint Extract] Attempting for tx: {sig_for_log}...")
    for instruction in parsed_tx_data.get("instructions", []):
        if instruction.get("programId") == PUMP_FUN_PROGRAM_ID:
            accounts = instruction.get("accounts", [])
            for acc in accounts:
                if isinstance(acc, str) and acc.endswith("pump"):
                    logging.info(
                        f"[Mint Extract] Using `endswith('pump')` heuristic from 'instructions' key. Found: {acc} for tx {sig_for_log}."
                    )
                    return acc
    logging.error(
        f"[Mint Extract] FAILED using `endswith('pump')` heuristic (from 'instructions' key) for tx {sig_for_log}."
    )
    logging.warning(
        "[Mint Extract] If this fails, the entire safety check for this token will be based on wrong/missing data."
    )
    return None


def extract_pool_address_from_parsed_tx(parsed_tx_data):
    if not parsed_tx_data or not isinstance(parsed_tx_data, dict):
        logging.error("[Pool Extract] Invalid parsed_tx_data.")
        return None
    sig_for_log = parsed_tx_data.get("signature", "N/A")[:10]
    logging.debug(f"[Pool Extract] Attempting for tx: {sig_for_log}...")
    instructions = parsed_tx_data.get("instructions")
    if not instructions or not isinstance(instructions, list):
        logging.debug(
            f"[Pool Extract] No top-level 'instructions' list in tx {sig_for_log}."
        )
        return None
    pump_fun_migrate_instruction = None
    for i, instruction in enumerate(instructions):
        if instruction.get("programId") == PUMP_FUN_PROGRAM_ID:
            pump_fun_migrate_instruction = instruction
            logging.debug(
                f"[Pool Extract] Assuming instruction {i} from 'instructions' key (Program: {PUMP_FUN_PROGRAM_ID}) is key Pump.fun instruction for tx {sig_for_log}."
            )
            break
    if not pump_fun_migrate_instruction:
        logging.debug(
            f"[Pool Extract] No top-level Pump.fun instruction found in 'instructions' key for tx {sig_for_log}."
        )
        return None
    accounts = pump_fun_migrate_instruction.get("accounts")
    if (
        not accounts
        or not isinstance(accounts, list)
        or len(accounts) <= PUMP_FUN_MIGRATE_POOL_ACCOUNT_INDEX
    ):
        logging.warning(
            f"[Pool Extract] Pump.fun instruction (from 'instructions' key) missing accounts or not enough accounts for pool index {PUMP_FUN_MIGRATE_POOL_ACCOUNT_INDEX} in tx {sig_for_log}. Accounts: {accounts}"
        )
        return None
    pool_address = accounts[PUMP_FUN_MIGRATE_POOL_ACCOUNT_INDEX]
    if not isinstance(pool_address, str) or not pool_address:
        logging.warning(
            f"[Pool Extract] Account at index {PUMP_FUN_MIGRATE_POOL_ACCOUNT_INDEX} (from 'instructions' key) is not valid address in tx {sig_for_log}: {pool_address}"
        )
        return None
    logging.info(
        f"[Pool Extract] Extracted pool address: {pool_address} using fixed index {PUMP_FUN_MIGRATE_POOL_ACCOUNT_INDEX} from 'instructions' key for tx {sig_for_log}."
    )
    return pool_address


async def subscribe():
    uri = HELIUS_RPC_URL.replace("https://", "wss://", 1)
    subscription_payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "logsSubscribe",
        "params": [{"mentions": [PUMP_FUN_PROGRAM_ID]}, {"commitment": "finalized"}],
    }
    reconnect_delay, max_reconnect_delay = 1, 60
    while True:
        try:
            logging.info(f"Connecting to WebSocket: {uri}")
            async with aiohttp.ClientSession() as session:
                async with websockets.connect(
                    uri, ping_interval=20, ping_timeout=20
                ) as ws:
                    logging.info("WebSocket connected.")
                    await ws.send(json.dumps(subscription_payload))
                    try:
                        cfm_str = await asyncio.wait_for(ws.recv(), timeout=10)
                        cfm_data = json.loads(cfm_str)
                        if cfm_data.get("result") and cfm_data.get("id") == 1:
                            logging.info(f"Sub confirmed: ID {cfm_data['result']}")
                        else:
                            logging.warning(
                                f"Unexpected sub response: {cfm_str[:200]}..."
                            )
                    except (asyncio.TimeoutError, json.JSONDecodeError) as e_sub:
                        logging.warning(
                            f"Sub confirmation error ({type(e_sub).__name__}). Reconnecting..."
                        )
                        raise websockets.exceptions.ConnectionClosedError(
                            1000, "Sub ack issue"
                        )
                    logging.info("✅ Listening for Pump.fun migrations...")
                    reconnect_delay = 1
                    while True:
                        try:
                            msg_str = await asyncio.wait_for(ws.recv(), timeout=60)
                        except asyncio.TimeoutError:
                            try:
                                await ws.ping()
                                await asyncio.wait_for(ws.pong(), timeout=10)
                                continue
                            except (
                                asyncio.TimeoutError,
                                websockets.exceptions.ConnectionClosed,
                            ):
                                logging.warning("Pong timeout/closed. Reconnecting...")
                                raise
                        try:
                            data = json.loads(msg_str)
                        except json.JSONDecodeError:
                            logging.error(f"JSON decode error: {msg_str[:200]}...")
                            continue
                        if data.get("method") == "logsNotification":
                            noti = (
                                data.get("params", {})
                                .get("result", {})
                                .get("value", {})
                            )
                            logs, sig = noti.get("logs", []), noti.get("signature")
                            if not sig or not any(
                                "Instruction: Migrate" in log for log in logs
                            ):
                                continue
                            logging.info(
                                f"\n>>> Detected potential Migrate tx: {sig} <<<"
                            )
                            tx_data = await fetch_parsed_transaction_details(
                                sig, session
                            )
                            if not tx_data:
                                logging.warning(f"Failed to fetch details for {sig}.")
                                continue
                            tx_err, meta_err = tx_data.get(
                                "transactionError"
                            ), tx_data.get("meta", {}).get("err")
                            if tx_err is None and meta_err is None:
                                logging.info(f"✅ Tx {sig} successful. Processing...")

                                token_mint_identifier = extract_migrated_mint(tx_data)
                                pool_addr = extract_pool_address_from_parsed_tx(tx_data)

                                if token_mint_identifier and pool_addr:
                                    logging.info(
                                        f"🪙 Graduated Candidate (using Pump.fun ID): {token_mint_identifier} | Pool: {pool_addr}"
                                    )
                                    loop = asyncio.get_running_loop()
                                    passes_checks = await loop.run_in_executor(
                                        None,
                                        perform_safety_checks,
                                        token_mint_identifier,
                                        pool_addr,
                                    )
                                    if passes_checks:
                                        save_token_info_to_file(
                                            token_mint_identifier, pool_addr
                                        )
                                    else:
                                        logging.info(
                                            f"Token ID {token_mint_identifier} FAILED safety checks. Not saving."
                                        )
                                elif token_mint_identifier:
                                    logging.warning(
                                        f"Extracted Token ID {token_mint_identifier} for {sig}, but NO pool. Cannot save/check."
                                    )
                                elif pool_addr:
                                    logging.warning(
                                        f"Extracted Pool {pool_addr} for {sig}, but NO token ID. Cannot save/check."
                                    )
                                else:
                                    logging.warning(
                                        f"Could NOT extract Token ID OR Pool from {sig}. Cannot save/check."
                                    )
                            else:
                                logging.warning(
                                    f"❌ Tx {sig} (Migrate) FAILED. TxErr: {tx_err}, MetaErr: {meta_err}"
                                )
        except (
            websockets.exceptions.ConnectionClosedError,
            websockets.exceptions.ConnectionClosedOK,
        ) as e_ws_closed:
            reason = (
                e_ws_closed.reason
                if hasattr(e_ws_closed, "reason") and e_ws_closed.reason
                else str(e_ws_closed)
            )
            logging.warning(
                f"WebSocket closed ({reason}). Reconnecting in {reconnect_delay}s..."
            )
        except Exception as e_outer:
            logging.error(
                f"Outer loop error ({type(e_outer).__name__}): {e_outer}. Reconnecting in {reconnect_delay}s...",
                exc_info=False,
            )
        await asyncio.sleep(reconnect_delay)
        reconnect_delay = min(reconnect_delay * 2, max_reconnect_delay)


if __name__ == "__main__":
    if not HELIUS_API_KEY or not MORALIS_API_KEY:
        logging.critical("API KEY(s) not set. Exiting.")
        sys.exit(1)
    try:
        with open("graduated_tokens.txt", "a") as f:
            pass
    except IOError as e:
        logging.error(f"Could not ensure graduated_tokens.txt exists: {e}")
        sys.exit(1)
    logging.info(
        "\n"
        + "=" * 70
        + "\nPump.fun Graduation Monitor with Safety Checks\n"
        + "=" * 70
    )
    logging.info(
        "Using Helius for real-time data & Moralis for historical swap analysis."
    )
    logging.info(
        "NOTE: Moralis Swap API data accuracy depends on their indexing coverage (incl. Pump.fun)."
    )
    logging.info(
        "The extract_migrated_mint and extract_pool_address_from_parsed_tx functions are CRITICAL and likely need adjustment based on Helius's current parsing of migration transactions."
    )
    logging.info(
        "This script is for informational purposes. NOT FINANCIAL ADVICE. DYOR.\n"
        + "=" * 70
        + "\n"
    )
    try:
        asyncio.run(subscribe())
    except KeyboardInterrupt:
        logging.info("Script interrupted. Exiting.")
    except Exception as e:
        logging.critical(f"Unhandled main exception: {e}", exc_info=True)
        sys.exit(1)
