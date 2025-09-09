import asyncio
import json
import os
import re  # Added
import time  # Added

from telethon import TelegramClient, events

from settings import PHONE_NUMBER, TELEGRAM_API_HASH, TELEGRAM_API_ID

# --- Telegram Configuration ---
TELETHON_SESSION_NAME = "sniper"  # Incremented session name
GMGN_BOT_TARGET = "@GMGN_sol_bot"  # Or the bot's user ID if known

# --- THIS SCRIPT'S SERVER Configuration (Listens for instructions) ---
CONTROLLER_SERVER_HOST = "127.0.0.1"
CONTROLLER_SERVER_PORT = 54321

# --- Strategy Configuration ---
STRATEGIES_CONFIG_FILE = "strategiesfile.json"
ACTIVE_STRATEGIES = set()

# --- Testing Mode Configuration ---
IS_TESTING_MODE = True
TESTING_INVESTMENT_DIVISOR = 6
MIN_INVESTMENT_USD_FOR_TESTING = 20

# --- Crucial Runtime Configuration: SOL/USD Price ---
CURRENT_SOL_USD_PRICE_ESTIMATE = 145.00

# --- New Configuration for Buy Confirmation & Retries ---
BUY_CONFIRMATION_TIMEOUT_SECONDS = 0.2  # Time to wait for a buy confirmation
MAX_BUY_RETRIES = 2  # Max number of retries for a single buy operation
SOL_AMOUNT_MATCH_TOLERANCE = (
    0.01  # Tolerance for matching (e.g. 0.1 requested vs 0.0998 confirmed)
)

# --- Global State Variables ---
pending_buy_confirmations = {}
pending_buys_lock = asyncio.Lock()

active_token_positions = {}
positions_lock = asyncio.Lock()

buy_attempt_counter = 0
buy_counter_lock = asyncio.Lock()

telegram_client_global = None  # Will be initialized in main


# --- Helper Functions ---
def load_available_strategies():
    if not os.path.exists(STRATEGIES_CONFIG_FILE):
        print(
            f"Error: Strategies configuration file '{STRATEGIES_CONFIG_FILE}' not found."
        )
        return []
    try:
        with open(STRATEGIES_CONFIG_FILE, "r") as f:
            strategies_data = json.load(f)
        if not isinstance(strategies_data, list):
            print(
                f"Error: '{STRATEGIES_CONFIG_FILE}' should contain a JSON list of strategies."
            )
            return []
        valid_strategies = []
        for i, strat_item in enumerate(strategies_data):
            if not isinstance(strat_item, dict):
                print(
                    f"Warning: Item at index {i} in '{STRATEGIES_CONFIG_FILE}' is not a dictionary. Skipping."
                )
                continue
            name_desc = strat_item.get("name_descriptive")
            if not name_desc:
                print(
                    f"Warning: Strategy at index {i} in '{STRATEGIES_CONFIG_FILE}' is missing 'name_descriptive'. Skipping."
                )
                continue
            valid_strategies.append(strat_item)
        return valid_strategies
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from '{STRATEGIES_CONFIG_FILE}'.")
        return []
    except Exception as e:
        print(f"An error occurred while loading strategies: {e}")
        return []


def select_active_strategies(available_strategies):
    global ACTIVE_STRATEGIES
    if not available_strategies:
        print("No strategies available to select.")
        return
    print("\nAvailable Strategies:")
    for i, strategy in enumerate(available_strategies):
        print(f"  {i + 1}. {strategy['name_descriptive']}")
    while True:
        try:
            prompt = "Enter the numbers of the strategies to activate (comma-separated, e.g., 1,3), or 'all': "
            selection_str = input(prompt).strip().lower()
            if not selection_str:
                print("No selection made. Please try again.")
                continue
            if selection_str == "all":
                selected_indices = list(range(len(available_strategies)))
            else:
                selected_indices = [
                    int(s.strip()) - 1 for s in selection_str.split(",")
                ]

            valid_selected_names = []
            has_invalid_selection = False
            for index in selected_indices:
                if 0 <= index < len(available_strategies):
                    valid_selected_names.append(
                        available_strategies[index]["name_descriptive"]
                    )
                else:
                    print(
                        f"Invalid selection: {index + 1}. Please choose from the list."
                    )
                    has_invalid_selection = True
                    break
            if has_invalid_selection:
                continue
            if not valid_selected_names:
                print("No valid strategies selected. Please try again.")
                continue

            ACTIVE_STRATEGIES = set(valid_selected_names)
            print("\n--- Active Strategies ---")
            for name in ACTIVE_STRATEGIES:
                print(f"  - {name}")
            print("-------------------------\n")
            break
        except ValueError:
            print("Invalid input. Please enter numbers separated by commas or 'all'.")
        except Exception as e:
            print(f"An error occurred during selection: {e}")


async def send_to_gmgm_bot(tg_client, message_text):
    if not tg_client or not tg_client.is_connected():
        print("Error: Telegram client not connected. Cannot send message.")
        return
    try:
        bot_entity = await tg_client.get_entity(GMGN_BOT_TARGET)
        await tg_client.send_message(bot_entity, message_text)
        print(f"Forwarded to GMGN Bot: {message_text}")
    except ConnectionError:
        print(f"Error: Connection lost while trying to send message to GMGN Bot.")
    except Exception as e:
        print(f"Error sending message to GMGN Bot: {e}")


# --- NEW GMGN Bot Message Handler ---
async def on_gmgm_message(event):
    global active_token_positions, pending_buy_confirmations
    message_text = event.raw_text
    # Note: Filtering by sender is implicitly handled by `chats=gmgm_entity` in add_event_handler

    print(
        f"[GMGN_HANDLER] Received from GMGN Bot: {message_text[:250].replace(os.linesep, ' ')}..."
    )

    success_match = re.search(
        r"✅ Success.*?\s*\| Cost ([\d.]+) SOL\s*\| Receive [\d,.]+ (\w+).*?Referral link.*?([1-9A-HJ-NP-Za-km-z]{32,44})",
        message_text,
        re.DOTALL | re.IGNORECASE,
    )

    if success_match:
        actual_sol_cost_str, token_symbol, token_mint = success_match.groups()
        actual_sol_cost = float(actual_sol_cost_str)
        print(
            f"[GMGN_HANDLER] ✅ Success for {token_symbol} ({token_mint}), Cost: {actual_sol_cost:.6f} SOL"
        )

        matched_buy_id = None
        matched_pending_entry = None

        async with pending_buys_lock:
            potential_matches = []
            for buy_id, entry in pending_buy_confirmations.items():
                if (
                    entry["token_mint"] == token_mint
                    and abs(entry["sol_amount_requested"] - actual_sol_cost)
                    <= SOL_AMOUNT_MATCH_TOLERANCE
                ):
                    potential_matches.append((buy_id, entry))

            if potential_matches:
                potential_matches.sort(
                    key=lambda x: x[1]["timestamp_sent"]
                )  # Prioritize older requests
                matched_buy_id, matched_pending_entry = potential_matches[0]
                del pending_buy_confirmations[matched_buy_id]
                print(
                    f"[GMGN_HANDLER] Matched pending buy ID: {matched_buy_id} (Strat: {matched_pending_entry['strategy_name']})"
                )

        if matched_pending_entry:
            async with positions_lock:
                position = active_token_positions.setdefault(
                    token_mint,
                    {
                        "token_symbol": token_symbol,
                        "strategies": {},
                        "last_activity_timestamp": time.time(),
                    },
                )
                position["token_symbol"] = token_symbol  # Ensure it's up-to-date

                position["strategies"][matched_pending_entry["strategy_name"]] = {
                    "initial_sol_request": matched_pending_entry[
                        "sol_amount_requested"
                    ],
                    "confirmed_sol_cost": actual_sol_cost,
                    "buy_timestamp": matched_pending_entry["timestamp_sent"],
                }
                position["last_activity_timestamp"] = time.time()
                print(
                    f"[GMGN_HANDLER] Token {token_symbol} ({token_mint}) position updated for strategy {matched_pending_entry['strategy_name']}."
                )
                print(
                    f"[GMGN_HANDLER] Active strategies for {token_symbol}: {list(position['strategies'].keys())}"
                )
        else:
            print(
                f"[GMGN_HANDLER] Success for {token_symbol} ({token_mint}), but no matching pending buy found. Manual trade or late/unexpected confirmation."
            )


# --- NEW Buy Confirmation Checker Task ---
async def check_buy_confirmation_task(buy_id, client_to_use):
    await asyncio.sleep(BUY_CONFIRMATION_TIMEOUT_SECONDS)

    async with pending_buys_lock:
        if buy_id not in pending_buy_confirmations:
            print(f"[CONFIRM_CHECKER] Buy ID {buy_id} no longer pending. Task exiting.")
            return

        details = pending_buy_confirmations[buy_id]

        if details["retries_done"] < MAX_BUY_RETRIES:
            details["retries_done"] += 1
            details["timestamp_sent"] = (
                time.time()
            )  # Update timestamp for this new attempt

            print(
                f"[CONFIRM_CHECKER] Buy {buy_id} for {details['token_mint']} (Strat: {details['strategy_name']}) timed out. Retrying ({details['retries_done']}/{MAX_BUY_RETRIES})."
            )

            gmgm_command_to_send = (
                f"/buy {details['token_mint']} {details['sol_amount_requested']:.6f}"
            )

            # Re-schedule checker BEFORE the awaitable send operation
            asyncio.create_task(check_buy_confirmation_task(buy_id, client_to_use))

            # Perform the send operation (can be done outside lock if send_to_gmgm_bot doesn't need lock)
            # We'll keep it simple; send_to_gmgm_bot doesn't acquire these specific locks.
            # Need to await this outside the lock to prevent potential deadlocks if send_to_gmgm_bot becomes complex.
        else:  # Max retries reached
            print(
                f"[CONFIRM_CHECKER] Buy {buy_id} for {details['token_mint']} (Strat: {details['strategy_name']}) FAILED after {MAX_BUY_RETRIES} retries. Removing from pending."
            )
            del pending_buy_confirmations[buy_id]
            return  # Stop here, no more retries or sending

    # If we decided to retry, gmgm_command_to_send will be set.
    # This block is now outside the lock.
    if "gmgm_command_to_send" in locals() and gmgm_command_to_send:
        await send_to_gmgm_bot(client_to_use, gmgm_command_to_send)


async def handle_instruction_from_listener(instruction_data, tg_client):
    global CURRENT_SOL_USD_PRICE_ESTIMATE, buy_attempt_counter, active_token_positions, pending_buy_confirmations

    if not isinstance(instruction_data, dict):
        print(
            f"[CONTROLLER] Invalid instruction format: Expected dict, got {type(instruction_data)}"
        )
        return

    instruction_type_from_sender = instruction_data.get("type")
    strategy_name = instruction_data.get("strategy_name")

    if instruction_type_from_sender == "SOL_PRICE_UPDATE":
        # (Existing SOL_PRICE_UPDATE logic - unchanged)
        new_sol_price = instruction_data.get("price_usd")
        if new_sol_price is not None:
            try:
                new_sol_price_float = float(new_sol_price)
                if new_sol_price_float > 0:
                    CURRENT_SOL_USD_PRICE_ESTIMATE = new_sol_price_float
                    print(
                        f"[CONTROLLER] Updated SOL/USD price estimate to: ${CURRENT_SOL_USD_PRICE_ESTIMATE:.2f}"
                    )
                else:
                    print(
                        f"[CONTROLLER] Invalid SOL_PRICE_UPDATE: price not positive ({new_sol_price})"
                    )
            except ValueError:
                print(
                    f"[CONTROLLER] Invalid SOL_PRICE_UPDATE: price not a number ({new_sol_price})"
                )
        return

    token_mint = instruction_data.get("token_mint")
    target_token_price_usd_at_signal = instruction_data.get("buy_price_target")
    investment_usd_from_signal = instruction_data.get("investment_usd")
    sell_reason = instruction_data.get("reason")

    if not strategy_name:
        print(
            f"[CONTROLLER] Incomplete instruction: 'strategy_name' missing. Data: {instruction_data}"
        )
        return

    print(f"\n--- [CONTROLLER] Received Instruction for Strategy: {strategy_name} ---")
    if strategy_name not in ACTIVE_STRATEGIES:
        print(
            f"[CONTROLLER] Strategy '{strategy_name}' is NOT active. Instruction ignored."
        )
        return

    print(f"[CONTROLLER] Strategy '{strategy_name}' is active. Processing instruction.")
    gmgm_command_to_send = None

    if instruction_type_from_sender == "BUY_INSTRUCTION":
        if not all(
            [
                token_mint,
                target_token_price_usd_at_signal is not None,
                investment_usd_from_signal is not None,
            ]
        ):
            print(f"[CONTROLLER] Incomplete BUY instruction data: {instruction_data}")
            return

        actual_usd_to_invest = investment_usd_from_signal
        if IS_TESTING_MODE:
            reduced_usd_amount = investment_usd_from_signal / TESTING_INVESTMENT_DIVISOR
            actual_usd_to_invest = max(
                reduced_usd_amount, MIN_INVESTMENT_USD_FOR_TESTING
            )
            print(
                f"[CONTROLLER] --- TESTING MODE: Original USD ${investment_usd_from_signal:.2f}, using reduced ${actual_usd_to_invest:.2f} ---"
            )

        if CURRENT_SOL_USD_PRICE_ESTIMATE <= 0:
            print(
                f"[CONTROLLER] Cannot BUY: Invalid SOL/USD price ({CURRENT_SOL_USD_PRICE_ESTIMATE})."
            )
            return

        sol_to_spend_for_buy = actual_usd_to_invest / CURRENT_SOL_USD_PRICE_ESTIMATE
        MIN_SOL_SPEND_FOR_BOT = 0.005
        if sol_to_spend_for_buy < MIN_SOL_SPEND_FOR_BOT:
            print(
                f"[CONTROLLER] Calculated SOL ({sol_to_spend_for_buy:.6f}) below min ({MIN_SOL_SPEND_FOR_BOT}). Target USD: ${actual_usd_to_invest:.2f}. Skipping buy for {token_mint[:10]}."
            )
            return

        async with buy_counter_lock:
            buy_attempt_counter += 1
            unique_buy_id = f"{strategy_name}_{token_mint[:6]}_{int(time.time())}_{buy_attempt_counter}"

        pending_entry = {
            "token_mint": token_mint,
            "strategy_name": strategy_name,
            "sol_amount_requested": sol_to_spend_for_buy,
            "timestamp_sent": time.time(),
            "retries_done": 0,
        }

        async with pending_buys_lock:
            pending_buy_confirmations[unique_buy_id] = pending_entry

        print(
            f"[CONTROLLER] Buy for {token_mint[:10]} by {strategy_name} (ID: {unique_buy_id}). SOL: {sol_to_spend_for_buy:.6f}. Added to pending."
        )

        gmgm_command_to_send = f"/buy {token_mint} {sol_to_spend_for_buy:.6f}"
        asyncio.create_task(
            check_buy_confirmation_task(unique_buy_id, tg_client)
        )  # Pass tg_client

    elif instruction_type_from_sender == "SELL_INSTRUCTION":
        if not token_mint:
            print(f"[CONTROLLER] Incomplete SELL instruction data: {instruction_data}")
            return

        sell_param_for_gmgm = "100%"  # Default

        async with positions_lock:
            if token_mint in active_token_positions:
                position_details = active_token_positions[token_mint]
                token_symbol_for_log = position_details.get(
                    "token_symbol", token_mint[:6]
                )

                if strategy_name in position_details["strategies"]:
                    num_confirmed_strategies_on_token = len(
                        position_details["strategies"]
                    )

                    if num_confirmed_strategies_on_token == 1:
                        sell_param_for_gmgm = "100%"
                        print(
                            f"[CONTROLLER] Sell by {strategy_name} for {token_symbol_for_log} (sole strategy). Selling {sell_param_for_gmgm}."
                        )
                    elif num_confirmed_strategies_on_token > 1:
                        sell_percentage = int(100 / num_confirmed_strategies_on_token)
                        sell_param_for_gmgm = f"{sell_percentage}%"
                        print(
                            f"[CONTROLLER] Sell by {strategy_name} for {token_symbol_for_log} ({num_confirmed_strategies_on_token} strategies active). Selling {sell_param_for_gmgm}."
                        )
                    else:  # Should not happen if strategy_name is a key
                        print(
                            f"[CONTROLLER_ERROR] Inconsistent state for {token_symbol_for_log}: strategy {strategy_name} found, but count is 0. Defaulting to 100%."
                        )
                        sell_param_for_gmgm = "100%"

                    del position_details["strategies"][strategy_name]
                    position_details["last_activity_timestamp"] = time.time()
                    print(
                        f"[CONTROLLER] Strategy {strategy_name} removed from tracking for {token_symbol_for_log} after sell signal."
                    )

                    if not position_details["strategies"]:
                        print(
                            f"[CONTROLLER] No more strategies on {token_symbol_for_log}. Removing token from active positions."
                        )
                        del active_token_positions[token_mint]
                else:
                    print(
                        f"[CONTROLLER] Sell by {strategy_name} for {token_symbol_for_log}, but strategy not in confirmed list. Defaulting sell to 100%."
                    )
            else:
                print(
                    f"[CONTROLLER] Sell by {strategy_name} for {token_mint[:10]}, but token not in active positions. Defaulting sell to 100%."
                )

        gmgm_command_to_send = f"/sell {token_mint} {sell_param_for_gmgm}"
        if sell_reason:
            print(f"[CONTROLLER] Sell instruction reason: {sell_reason}")
    else:
        print(
            f"[CONTROLLER] Unknown instruction type '{instruction_type_from_sender}'."
        )
        return

    if gmgm_command_to_send:
        await send_to_gmgm_bot(tg_client, gmgm_command_to_send)
    elif instruction_type_from_sender in ["BUY_INSTRUCTION", "SELL_INSTRUCTION"]:
        # This case should ideally not be hit if logic is correct for BUY/SELL
        print(
            f"[CONTROLLER] Could not determine GMGN command for instruction: {instruction_data}"
        )


async def instruction_server_client_connected_cb(reader, writer):
    peername = writer.get_extra_info("peername")
    print(f"[CONTROLLER_SERVER] Instruction client connected: {peername}")
    global telegram_client_global  # Used by handle_instruction_from_listener

    buffer = ""
    try:
        while True:
            data = await reader.read(4096)
            if not data:
                print(
                    f"[CONTROLLER_SERVER] Instruction client {peername} disconnected."
                )
                break
            buffer += data.decode("utf-8", errors="ignore")
            while "\n" in buffer:
                json_str, buffer = buffer.split("\n", 1)
                if json_str.strip():
                    try:
                        instruction_data = json.loads(json_str)
                        await handle_instruction_from_listener(
                            instruction_data, telegram_client_global
                        )
                    except json.JSONDecodeError:
                        print(
                            f"[CONTROLLER_SERVER] Failed to decode JSON from {peername}: {json_str[:200]}..."
                        )
                    except Exception as e:
                        print(
                            f"[CONTROLLER_SERVER] Error processing instruction from {peername}: {e}"
                        )
                        import traceback

                        traceback.print_exc()
    except ConnectionResetError:
        print(f"[CONTROLLER_SERVER] Connection reset by client {peername}.")
    except asyncio.CancelledError:
        print(f"[CONTROLLER_SERVER] Instruction handler for {peername} cancelled.")
    except Exception as e:
        print(
            f"[CONTROLLER_SERVER] Error in client connection handler for {peername}: {e}"
        )
    finally:
        print(
            f"[CONTROLLER_SERVER] Closing connection to instruction client {peername}."
        )
        if not writer.is_closing():
            writer.close()
            try:
                await writer.wait_closed()
            except Exception as e_close:
                print(f"Error during writer.wait_closed() for {peername}: {e_close}")


async def main():
    global telegram_client_global

    print("[CONTROLLER] Initializing Telegram client...")
    telegram_client_global = TelegramClient(
        TELETHON_SESSION_NAME, TELEGRAM_API_ID, TELEGRAM_API_HASH
    )
    server_instance = None

    try:
        await telegram_client_global.connect()
        if not await telegram_client_global.is_user_authorized():
            print(
                "[CONTROLLER] Telegram client not authorized. Sending code request..."
            )
            await telegram_client_global.send_code_request(PHONE_NUMBER)
            try:
                await telegram_client_global.sign_in(
                    PHONE_NUMBER, input("Enter the code: ")
                )
            except Exception as e:
                print(f"[CONTROLLER] Sign in failed: {e}")
                return
        print("[CONTROLLER] Telegram client initialized and authorized.")

        available_strategies = load_available_strategies()
        if not available_strategies:
            print("[CONTROLLER] Exiting: No strategies loaded.")
            return
        select_active_strategies(available_strategies)
        if not ACTIVE_STRATEGIES:
            print("[CONTROLLER] Exiting: No strategies activated.")
            return

        # Register GMGN Bot message handler
        try:
            gmgm_entity = await telegram_client_global.get_entity(GMGN_BOT_TARGET)
            telegram_client_global.add_event_handler(
                on_gmgm_message, events.NewMessage(chats=gmgm_entity)
            )
            print(
                f"[CONTROLLER] GMGN Bot message handler registered for entity: {gmgm_entity.id if hasattr(gmgm_entity, 'id') else GMGN_BOT_TARGET}"
            )
        except ValueError as e:
            print(
                f"[CONTROLLER_ERROR] Could not find GMGN Bot entity '{GMGN_BOT_TARGET}'. Ensure it's a valid username or ID. Error: {e}"
            )
            print(
                "[CONTROLLER_ERROR] The GMGN Bot message handler will NOT work. Exiting."
            )
            return
        except Exception as e:
            print(
                f"[CONTROLLER_ERROR] Unexpected error getting GMGN Bot entity or adding handler: {e}"
            )
            return

        server_instance = await asyncio.start_server(
            instruction_server_client_connected_cb,
            CONTROLLER_SERVER_HOST,
            CONTROLLER_SERVER_PORT,
        )
        addr = server_instance.sockets[0].getsockname()
        print(f"[CONTROLLER] Instruction server listening on {addr}")
        print("[CONTROLLER] Ready and waiting for instructions. Press Ctrl+C to stop.")

        async with server_instance:
            await server_instance.serve_forever()

    except KeyboardInterrupt:
        print("\n[CONTROLLER] Ctrl+C received. Shutting down...")
    except Exception as e:
        print(f"[CONTROLLER] An error occurred in main: {e}")
        import traceback

        traceback.print_exc()
    finally:
        if server_instance:
            print("[CONTROLLER] Closing instruction server...")
            server_instance.close()
            await server_instance.wait_closed()
            print("[CONTROLLER] Instruction server closed.")
        if telegram_client_global and telegram_client_global.is_connected():
            print("[CONTROLLER] Disconnecting Telegram client.")
            await telegram_client_global.disconnect()
        print("[CONTROLLER] Script finished.")


if __name__ == "__main__":
    asyncio.run(main())
