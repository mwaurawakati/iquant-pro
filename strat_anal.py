from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --- Configuration ---
csv_file_path = "sent_instructions_log_v2.csv"  # <--- Updated file name

try:
    df = pd.read_csv(csv_file_path, sep=",")  # Assuming comma-separated
except FileNotFoundError:
    print(f"Error: The file '{csv_file_path}' was not found.")
    print("Please make sure the file exists and the path is correct.")
    exit()
except Exception as e:
    print(f"Error reading the CSV file: {e}")
    print(
        "Make sure the file is correctly formatted and the separator (sep) is correct."
    )
    exit()

# --- 1. Parse the Data ---
try:
    df["price_at_signal"] = pd.to_numeric(df["price_at_signal"])
    df["investment_usd_at_buy"] = pd.to_numeric(df["investment_usd_at_buy"])
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], format="ISO8601")
except KeyError as e:
    print(f"Error: Column {e} not found in the CSV. Please check column names.")
    print(f"Available columns are: {df.columns.tolist()}")
    exit()
except ValueError as e:
    print(f"Error converting column types (likely timestamp): {e}")
    exit()
except Exception as e:
    print(f"Error converting column types (general): {e}")
    exit()

# Sort by timestamp to process trades in chronological order
df = df.sort_values(by="timestamp_utc").reset_index(drop=True)

# --- 2. Identify Trades & 3. Calculate PNL ---
# Key for open_positions: (strategy_name, token_mint)
# Value: {'buy_price', 'initial_investment', 'buy_timestamp', 'token_symbol'}
open_positions = {}
pnl_per_strategy = defaultdict(list)  # For the plot

# New list to store details of all completed trades
all_completed_trades = []

for index, row in df.iterrows():
    try:
        strategy = row["strategy_name"]
        instruction_type = row["instruction_type"]
        price = row["price_at_signal"]
        token_mint = row["token_mint"]
        token_symbol = row["token_symbol"]  # Get token symbol
        timestamp = row["timestamp_utc"]  # Get current timestamp
    except KeyError as e:
        print(f"Error: Missing expected column {e} in row {index}. Skipping this row.")
        continue

    position_key = (strategy, token_mint)

    if instruction_type == "BUY":
        if position_key in open_positions:
            print(
                f"Warning: New BUY for already open position '{strategy}' on token '{token_symbol}' ({token_mint}). "
                f"Previous open BUY for this strategy/token will be overwritten."
            )

        open_positions[position_key] = {
            "buy_price": price,
            "initial_investment": row["investment_usd_at_buy"],
            "buy_timestamp": timestamp,
            "token_symbol": token_symbol,
        }

    elif instruction_type == "SELL":
        if position_key in open_positions:
            buy_info = open_positions[position_key]

            initial_investment = buy_info["initial_investment"]
            buy_price = buy_info["buy_price"]
            buy_timestamp = buy_info["buy_timestamp"]

            if pd.isna(initial_investment) or pd.isna(buy_price):
                print(
                    f"Error: Missing buy_price or initial_investment for strategy '{strategy}', token '{token_symbol}' (prior BUY). Cannot calculate PNL. Skipping."
                )
                if position_key in open_positions:
                    del open_positions[position_key]
                continue

            if buy_price == 0:
                print(
                    f"Error: Buy price for strategy '{strategy}', token '{token_symbol}' was zero. PNL for this trade set to -initial_investment."
                )
                pnl = -initial_investment if not pd.isna(initial_investment) else 0.0
            else:
                tokens_bought = initial_investment / buy_price
                sell_value = (
                    tokens_bought * price
                )  # `price` is the sell_price from current row
                pnl = sell_value - initial_investment

            pnl_per_strategy[strategy].append(pnl)  # Still used for the plot

            # Store detailed trade info
            all_completed_trades.append(
                {
                    "strategy_name": strategy,
                    "token_mint": token_mint,
                    "token_symbol": token_symbol,
                    "buy_price": buy_price,
                    "sell_price": price,  # current row's price is sell price
                    "buy_timestamp": buy_timestamp,
                    "sell_timestamp": timestamp,  # current row's timestamp is sell time
                    "investment_usd": initial_investment,
                    "pnl": pnl,
                }
            )

            del open_positions[position_key]  # Close the trade for this strategy/token
        else:
            print(
                f"Warning: SELL instruction for strategy '{strategy}', token '{token_symbol}' ({token_mint}) "
                f"without a corresponding open BUY position. Ignoring this SELL."
            )

# --- 4. Plot Cumulative PNL ---
plt.figure(figsize=(14, 8))
if not pnl_per_strategy:
    print("No completed trades found to plot PNL.")
else:
    for strategy_name, pnl_list in pnl_per_strategy.items():
        if not pnl_list:
            continue
        cumulative_pnl = np.cumsum(pnl_list)
        trade_numbers = np.arange(1, len(cumulative_pnl) + 1)
        plt.plot(
            trade_numbers,
            cumulative_pnl,
            marker="o",
            linestyle="-",
            label=strategy_name,
        )

    plt.title("Cumulative PNL per Strategy (Over Trades)")
    plt.xlabel("Trade Number")
    plt.ylabel("Cumulative PNL (USD)")
    plt.legend(loc="best", fontsize="small")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.axhline(0, color="grey", linestyle="-", linewidth=0.8)
    plt.tight_layout()
    plt.show()

# --- 5. PNL Summary & Top Tokens ---
print("\n--- PNL Summary & Top Tokens per Strategy ---")
if not all_completed_trades:
    print("No completed trades to analyze for top tokens.")
else:
    trades_df = pd.DataFrame(all_completed_trades)

    for strategy_name in trades_df["strategy_name"].unique():
        print(f"\n--- Strategy: {strategy_name} ---")
        strategy_trades_df = trades_df[trades_df["strategy_name"] == strategy_name]

        # Overall strategy stats
        total_pnl_strategy = strategy_trades_df["pnl"].sum()
        num_trades_strategy = len(strategy_trades_df)
        avg_pnl_strategy = (
            total_pnl_strategy / num_trades_strategy if num_trades_strategy > 0 else 0
        )
        win_trades_strategy = len(strategy_trades_df[strategy_trades_df["pnl"] > 0])
        loss_trades_strategy = len(strategy_trades_df[strategy_trades_df["pnl"] < 0])
        win_rate_strategy = (
            (win_trades_strategy / num_trades_strategy * 100)
            if num_trades_strategy > 0
            else 0
        )

        print(f"  Overall Stats for this Strategy:")
        print(f"    Total Trades: {num_trades_strategy}")
        print(
            f"    Winning Trades: {win_trades_strategy}, Losing Trades: {loss_trades_strategy}"
        )
        print(f"    Win Rate: {win_rate_strategy:.2f}%")
        print(f"    Total PNL: ${total_pnl_strategy:.2f}")
        print(f"    Average PNL per Trade: ${avg_pnl_strategy:.2f}")

        # Token-specific PNL
        token_pnl_summary = (
            strategy_trades_df.groupby(["token_symbol", "token_mint"])["pnl"]
            .agg(["sum", "count"])
            .reset_index()
        )
        token_pnl_summary = token_pnl_summary.rename(
            columns={"sum": "total_pnl", "count": "trade_count"}
        )
        token_pnl_summary = token_pnl_summary.sort_values(
            by="total_pnl", ascending=False
        )

        print(f"\n  Top Performing Tokens for '{strategy_name}' (up to 10):")
        if token_pnl_summary.empty:
            print("    No token-specific PNL data for this strategy.")
        else:
            for i, token_row in enumerate(token_pnl_summary.head(10).itertuples()):
                print(
                    f"    {i+1}. Token: {token_row.token_symbol} ({token_row.token_mint})"
                )
                print(
                    f"       Total PNL from this token: ${token_row.total_pnl:.2f} from {token_row.trade_count} trades"
                )

                # Display individual trades for this top token under this strategy
                token_specific_trades = strategy_trades_df[
                    (strategy_trades_df["token_mint"] == token_row.token_mint)
                    & (strategy_trades_df["token_symbol"] == token_row.token_symbol)
                ].sort_values(
                    by="buy_timestamp"
                )  # Show trades chronologically

                print("       Individual Trades:")
                for trade_idx, trade in enumerate(token_specific_trades.itertuples()):
                    print(f"         - Trade {trade_idx + 1}:")
                    print(
                        f"           Buy : {trade.buy_timestamp} @ ${trade.buy_price:.6e} (Invested: ${trade.investment_usd:.2f})"
                    )
                    print(
                        f"           Sell: {trade.sell_timestamp} @ ${trade.sell_price:.6e}"
                    )
                    print(f"           PNL : ${trade.pnl:.2f}")
                print("-" * 20)


if open_positions:
    print("\n--- Strategies/Tokens with Still Open Positions ---")
    for (strategy, token_mint), info in open_positions.items():
        print(
            f"Strategy: {strategy}, Token: {info['token_symbol']} ({token_mint}), "
            f"Bought at: ${info['buy_price']:.5e} on {info['buy_timestamp']}, "
            f"Initial Investment: ${info['initial_investment']:.2f}"
        )
else:
    print("\n--- No open positions remaining. ---")
