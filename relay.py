# copy_sniper.py

import asyncio  # For timed removal from cache
import logging
import re

from telethon import TelegramClient, events

# —————————————————————————————————————————————
#  CONFIGURATION (hard-coded)
# —————————————————————————————————————————————
API_ID = 27444549
API_HASH = "0e422bdddacbe8b4212c4ebcc17e0153"
PHONE = "+33668770384"
SESSION_NAME = "gmgm_trader_session"
SNIPER_BOT = "@GMGN_sol_bot"
TARGET_GROUP_ID = -1002292726340
PROCESSED_MESSAGE_CACHE_DURATION = (
    60  # Seconds to keep a message ID in cache to prevent reprocessing edits
)

# —————————————————————————————————————————————
#  LOGGING
# —————————————————————————————————————————————
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.DEBUG,  # Keep DEBUG for now, can change to INFO later
)
log = logging.getLogger("sniper-copy")

# —————————————————————————————————————————————
#  GLOBAL CACHE FOR PROCESSED MESSAGES
# —————————————————————————————————————————————
processed_sell_message_ids = set()

# —————————————————————————————————————————————
#  TELETHON CLIENT SETUP
# —————————————————————————————————————————————
client = TelegramClient(SESSION_NAME, API_ID, API_HASH)


async def remove_from_cache_after_delay(message_id, delay):
    """Removes a message ID from the cache after a specified delay."""
    await asyncio.sleep(delay)
    try:
        processed_sell_message_ids.remove(message_id)
        log.debug(
            f"Removed message ID {message_id} from processed_sell_message_ids cache after {delay}s."
        )
    except KeyError:
        log.debug(
            f"Message ID {message_id} was already removed from cache or never added for timed removal."
        )


async def process_message_content(message_entity, event_type="New"):
    """
    Processes the content of a message (either new or edited)
    to identify Buy or Sell PnL reports.
    """
    message_text = message_entity.text
    message_id = (
        message_entity.id
    )  # This is the ID of the original message from SNIPER_BOT

    if not message_text:
        log.debug(f"{event_type} Message {message_id} has no text. Skipping.")
        return

    log.debug(
        f"--- {event_type.upper()} RAW MESSAGE RECEIVED (ID: {message_id}) ---\n'{message_text}'\n--- END RAW MESSAGE ---"
    )
    lines = message_text.splitlines()
    if not lines:
        log.debug(
            f"{event_type} Message {message_id} is empty after splitting lines. Skipping."
        )
        return

    # Log lines for debugging (can be commented out later)
    # log.debug(f"{event_type} Message {message_id} - Lines:")
    # for i, l_debug in enumerate(lines):
    #     log.debug(f"  Line {i}: '{l_debug.strip()}'")

    target_peer = await client.get_entity(TARGET_GROUP_ID)

    # --- Try to identify as a BUY confirmation message ---
    # For BUYs, we generally don't need to worry about dupes from edits as much,
    # as their structure is simple and less likely to be edited into a different state
    # that re-triggers. If it becomes an issue, similar caching can be added for buys.
    buy_regex = r"🚀\s+(.+?)\s+Buy\s+([\d.]+)\s+SOL"
    for line_idx, line_content in enumerate(lines):
        buy_match = re.search(buy_regex, line_content.strip())
        if buy_match:
            token_name = buy_match.group(1).strip()
            sol_amount = buy_match.group(2).strip()
            log.info(
                f"{event_type} Message ID {message_id}: Identified as BUY message on line {line_idx} ('{line_content.strip()}')."
            )

            output_message_lines = [
                "Machine printer activated 📠💸",
                f"Successfully BOUGHT {token_name} with {sol_amount} SOL!",
                "------",
            ]
            output_message = "\n".join(output_message_lines)

            await client.send_message(target_peer, output_message)
            log.info(
                f"Processed BUY message for {token_name} ({event_type} ID: {message_id}). Sent to target."
            )
            return  # Buy found, stop processing this message further for sell.

    # --- If not a BUY, try to identify as a SELL PnL report message ---
    pnl_percentage_str = None
    pnl_line_full = None
    is_confirmed_sell_result = False
    pnl_section_started = False

    pnl_regex = r"🚀 PnL\s*([+-]?[\d.]+)\s*%"

    for line_idx, line in enumerate(lines):
        clean_line = line.strip()

        if not pnl_section_started:
            if clean_line.startswith("🎉"):
                pnl_section_started = True
                log.debug(
                    f"{event_type} Message ID {message_id}: PnL section started with line {line_idx}: '{clean_line}'"
                )

        if pnl_section_started:
            # log.debug(f"{event_type} Message ID {message_id}: Checking line {line_idx} ('{clean_line}') within PnL section.") # Can be verbose
            if not pnl_line_full:
                pnl_match = re.search(pnl_regex, clean_line)
                if pnl_match:
                    pnl_percentage_str = pnl_match.group(1)
                    pnl_line_full = clean_line
                    log.debug(
                        f"{event_type} Message ID {message_id}: PnL line found: '{pnl_line_full}', Extracted PnL value: {pnl_percentage_str}"
                    )

            if "💰 Sold" in clean_line or clean_line.startswith(
                "| Sold"
            ):  # Check for sell confirmation
                is_confirmed_sell_result = True
                log.debug(
                    f"{event_type} Message ID {message_id}: Sell confirmation line found: '{clean_line}'"
                )

            if pnl_line_full and is_confirmed_sell_result:  # Optimization
                break

    if (
        pnl_section_started
        and pnl_percentage_str
        and pnl_line_full
        and is_confirmed_sell_result
    ):
        # Successfully identified a Sell PnL message

        # Check if this message ID has already been processed for a sell
        if message_id in processed_sell_message_ids:
            log.info(
                f"{event_type} Message ID {message_id}: Is a Sell PnL message, but already processed. Skipping duplicate send."
            )
            return

        log.info(
            f"{event_type} Message ID {message_id}: All conditions MET for Sell PnL processing. Adding to cache."
        )
        processed_sell_message_ids.add(message_id)
        # Schedule removal from cache to free memory and allow reprocessing if the same message ID is somehow reused much later
        # (though unlikely for unique transaction messages)
        asyncio.create_task(
            remove_from_cache_after_delay(message_id, PROCESSED_MESSAGE_CACHE_DURATION)
        )

        dollar_pnl_prefix = ""
        try:
            pnl_value = float(pnl_percentage_str)
            if pnl_value >= 0:
                dollar_pnl_prefix = "+"
        except ValueError:
            log.warning(
                f"Could not convert PnL '{pnl_percentage_str}' to float for sign determination."
            )
            if not pnl_percentage_str.startswith("-"):
                dollar_pnl_prefix = "+"

        output_message_lines = [
            "Machine printer activated 📠💰",
            pnl_line_full,
            f"🔥 {dollar_pnl_prefix}{pnl_percentage_str}$",
            "------",
        ]
        output_message = "\n".join(output_message_lines)

        await client.send_message(target_peer, output_message)
        log.info(
            f"Processed SELL PnL message ({event_type} ID: {message_id}). PnL: {pnl_percentage_str}%. Sent to target."
        )
        return
    else:
        # This part logs if a message was not a buy and did not meet all sell PnL criteria
        # We only want to log this verbosely if it's not a simple intermediate message we expect to ignore.
        # A message is an intermediate sell message if it's from SNIPER_BOT and contains "Sell" but no PnL section.
        is_intermediate_sell_signal = False
        if (
            any(" Sell " in l for l in lines) and not pnl_section_started
        ):  # Simple check for intermediate sell messages
            is_intermediate_sell_signal = True

        if (
            not any(re.search(buy_regex, l.strip()) for l in lines)
            and not is_intermediate_sell_signal
        ):
            log.info(
                f"{event_type} Message ID {message_id}: Not processed as specific Buy or fully formed Sell PnL. Condition states for Sell PnL attempt:"
            )
            log.info(
                f"  - PnL section started (found '🎉' line): {pnl_section_started}"
            )
            log.info(
                f"  - PnL string extracted (value): {'Yes ('+pnl_percentage_str+')' if pnl_percentage_str else 'No'}"
            )
            log.info(
                f"  - PnL full line captured: {'Yes ('+pnl_line_full+')' if pnl_line_full else 'No'}"
            )
            log.info(
                f"  - Sell result confirmed via '💰 Sold' or '| Sold': {is_confirmed_sell_result}"
            )
        elif is_intermediate_sell_signal:
            log.debug(
                f"{event_type} Message ID {message_id}: Identified as an intermediate sell signal, awaiting full PnL details."
            )

    # log.debug(f"{event_type} Message {message_id} did not match specific Buy or Sell PnL formatting rules. Skipping custom format.")


@client.on(events.NewMessage(chats=SNIPER_BOT))
async def new_message_handler(event):
    log.debug(f"NewMessage event received for message ID: {event.message.id}")
    try:
        await process_message_content(event.message, event_type="New")
    except Exception:
        log.exception(f"Processing failed for new message {event.message.id}")


@client.on(events.MessageEdited(chats=SNIPER_BOT))
async def edited_message_handler(event):
    log.debug(f"MessageEdited event received for message ID: {event.message.id}")
    try:
        await process_message_content(event.message, event_type="Edited")
    except Exception:
        log.exception(f"Processing failed for edited message {event.message.id}")


async def main():
    try:
        # ... (rest of main function as before)
        if not client.is_connected():
            await client.connect()

        if not await client.is_user_authorized():
            log.error(
                "Client is not authorized. Please run the script interactively once to log in, or ensure PHONE is correct and you can receive codes."
            )
            print(
                "Stopping due to authorization issue. Please ensure session is valid."
            )
            return

        target_entity_info = "Unknown"
        try:
            target_entity = await client.get_entity(TARGET_GROUP_ID)
            target_entity_info = f"{target_entity.title if hasattr(target_entity, 'title') else target_entity.id}"
        except ValueError as e:
            log.error(
                f"Could not get target entity for ID {TARGET_GROUP_ID}: {e}. Is the ID correct and is the bot in the group/channel?"
            )
            return
        except Exception as e:
            log.error(
                f"Unexpected error getting target entity for ID {TARGET_GROUP_ID}: {e}"
            )
            return

        log.info(f"Resolved target entity: {target_entity_info}")
        log.info(f"Bot will listen for messages from: {SNIPER_BOT}")

        print("🚀 Listening for sniper messages (new and edits)…")
        await client.run_until_disconnected()
    except Exception as e:
        log.exception(f"An error occurred in main: {e}")
    finally:
        if client.is_connected():
            await client.disconnect()
            log.info("Client disconnected.")


if __name__ == "__main__":
    try:
        with client:
            log.info("Client starting...")
            client.loop.run_until_complete(main())
    except TypeError as e:
        if "interpreted as an event loop" in str(e):
            log.error(
                "Telethon event loop issue. This can happen with certain Python/Telethon versions or async environments."
            )
        log.critical(f"Critical TypeError during startup: {e}", exc_info=True)
    except Exception as e:
        log.critical(f"Critical error during startup or main loop: {e}", exc_info=True)
    except KeyboardInterrupt:
        log.info("Shutdown requested by user (Ctrl+C).")
    finally:
        log.info("Application shutting down.")
        if (
            client.is_connected()
            and hasattr(client, "is_stopping")
            and not client.is_stopping()
        ):
            if client.loop.is_running():
                client.loop.run_until_complete(client.disconnect())
            else:
                # If the loop isn't running, we might need a new one just to disconnect
                # This part is tricky and might depend on how the script exits.
                # For now, a simple attempt. In robust apps, shutdown sequences are more complex.
                try:
                    loop = asyncio.get_event_loop()
                    if loop.is_running():
                        loop.create_task(client.disconnect())
                    else:
                        loop.run_until_complete(client.disconnect())
                except RuntimeError:  # If no event loop is available
                    asyncio.run(client.disconnect())  # Try to run it in a new loop
