import json
import sys

import requests

# Removed datetime import as strict parsing is no longer needed for input

# --- Import API Key from settings.py ---
try:
    from settings import MORALIS_API_KEY
except ImportError:
    print("Error: Could not import MORALIS_API_KEY from settings.py")
    print(
        "Please create a settings.py file in the same directory with: MORALIS_API_KEY = 'YOUR_API_KEY'"
    )
    sys.exit(1)


def fetch_solana_ohlcv():
    """
    Fetches OHLCV data for a Solana pair using the Moralis API based on user input.
    Loads API key from settings.py. Accepts Moment.js compatible date/time strings.
    """
    print("--- Moralis Solana OHLCV Fetcher ---")
    print("API Key loaded from settings.py")  # Indicate where the key is coming from

    # --- Get Required User Inputs ---

    network = (
        input(
            "Enter network (e.g., mainnet, devnet, testnet) [default: mainnet]: "
        ).strip()
        or "mainnet"
    )

    pair_address = input("Enter the Pair Address: ").strip()
    if not pair_address:
        print("Pair Address is required. Exiting.")
        sys.exit(1)

    timeframe = input(
        "Enter the Timeframe (e.g., 1s, 1m, 5m, 15m, 30m, 1h, 4h, 1d, 7d, 30d): "
    ).strip()
    if not timeframe:
        print("Timeframe is required. Exiting.")
        sys.exit(1)

    # Ask for dates/times - Accept Moment.js compatible formats
    print("\nEnter dates/times in a format like YYYY-MM-DDTHH:mm:ss or YYYY-MM-DD.")
    print("The API uses Moment.js to parse, so various formats might work.")
    while True:
        fromDate_str = input("Enter the Start Date and Time: ").strip()
        if not fromDate_str:
            print("Start Date and Time is required.")
            continue
        # We rely on the API's parsing for momentjs compatibility
        # Just check if the input is not empty
        break

    while True:
        toDate_str = input("Enter the End Date and Time: ").strip()
        if not toDate_str:
            print("End Date and Time is required.")
            continue
        # We rely on the API's parsing for momentjs compatibility
        # Just check if the input is not empty
        break

    # --- Optional Inputs (add more if needed) ---
    # currency = input("Enter the Currency (e.g., usd, native) [default: usd]: ").strip() or "usd"
    currency = "usd"  # Defaulting to usd as per example

    # --- Construct API URL and Parameters ---

    # Base URL for the endpoint
    base_url = "https://solana-gateway.moralis.io/token"

    # Construct the full endpoint URL with path parameters
    endpoint_url = f"{base_url}/{network}/pairs/{pair_address}/ohlcv"

    # Query parameters dictionary
    params = {
        "timeframe": timeframe,
        "currency": currency,
        "fromDate": fromDate_str,  # Pass the user's input directly
        "toDate": toDate_str,  # Pass the user's input directly
        # "limit": 100 # Uncomment and adjust if you want a default limit
        # "cursor": "..." # Uncomment and use if fetching subsequent pages
    }

    # Headers including the API key loaded from settings
    headers = {
        "Accept": "application/json",
        "X-API-Key": MORALIS_API_KEY,  # Using the imported key
    }

    print(f"\nAttempting to fetch data for Pair: {pair_address} on {network}")
    print(f"Timeframe: {timeframe}, From: {fromDate_str}, To: {toDate_str}")

    # --- Make the API Request ---
    try:
        response = requests.get(endpoint_url, headers=headers, params=params)

        # Raise an HTTPError for bad responses (4xx or 5xx)
        response.raise_for_status()

        # --- Print the JSON Response ---
        print("\n--- API Response (JSON) ---")
        try:
            # Attempt pretty printing if it's valid JSON
            print(json.dumps(response.json(), indent=4))
        except json.JSONDecodeError:
            # Fallback to printing raw text if not valid JSON (shouldn't happen with 200)
            print("Could not decode JSON, printing raw response text:")
            print(response.text)

    except requests.exceptions.HTTPError as e:
        print(f"\nHTTP error occurred: {e}")
        print(f"Status Code: {e.response.status_code}")
        try:
            print("Response body:")
            # Try to print JSON error response if available
            print(json.dumps(e.response.json(), indent=4))
        except (
            json.JSONDecodeError,
            TypeError,
        ):  # Handle potential TypeError if response.json() isn't possible
            # Print raw text if the error response isn't JSON or readable
            print(e.response.text)

    except requests.exceptions.RequestException as e:
        print(f"\nAn error occurred while making the request: {e}")


# --- Run the script ---
if __name__ == "__main__":
    fetch_solana_ohlcv()
