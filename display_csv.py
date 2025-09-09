import os  # For checking file existence

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Define the essential columns the CSV must have for the script to work.
# The script will look for columns with these exact names.
# investment_usd_at_buy is now essential for the requested P&L calculation.
ESSENTIAL_COLUMNS = [
    "instruction_id",  # Unique ID for the instruction (not directly used in P&L but good to have)
    "instruction_type",  # 'BUY' or 'SELL'
    "strategy_name",  # The name of the strategy
    "token_mint",  # Unique identifier for the token/asset
    "token_symbol",  # User-friendly symbol for the token (e.g., BTC, ETH)
    "price_at_signal",  # Price at which the buy/sell signal occurred
    "investment_usd_at_buy",  # Investment amount in USD (NOW USED in calculation)
]

# Optional columns - the script can function without them, but they might be used for other analyses.
OPTIONAL_COLUMNS = [
    "base_strategy_type",  # Base strategy type (e.g., 'Fibo')
    "details",  # Extra details about the trade
]


def load_and_validate_data(csv_file_path):
    """
    Loads data from a CSV file, validates required columns, and performs basic type conversions.
    Returns the DataFrame *before* dropping rows for P&L calculation, but after basic type coercion.
    """
    if not os.path.exists(csv_file_path):
        print(f"Error: The file '{csv_file_path}' was not found.")
        return None

    try:
        df = pd.read_csv(csv_file_path, low_memory=False)
        print(
            f"Successfully loaded '{csv_file_path}'. Found columns: {df.columns.tolist()}"
        )
    except Exception as e:
        print(f"Error reading CSV file '{csv_file_path}': {e}")
        return None

    # Validate essential columns
    missing_essential_cols = [col for col in ESSENTIAL_COLUMNS if col not in df.columns]
    if missing_essential_cols:
        print(
            f"\nError: Your CSV file is missing the following essential columns: {', '.join(missing_essential_cols)}"
        )
        print(
            f"Please ensure your CSV contains at least these columns (case-sensitive): {', '.join(ESSENTIAL_COLUMNS)}"
        )
        return None

    # Perform basic type conversions, but keep rows with issues (they will be dropped later for P&L)
    try:
        # Coerce price_at_signal to numeric, invalid values become NaN
        df["price_at_signal"] = pd.to_numeric(df["price_at_signal"], errors="coerce")
        # Coerce investment_usd_at_buy to numeric, invalid values become NaN
        df["investment_usd_at_buy"] = pd.to_numeric(
            df["investment_usd_at_buy"], errors="coerce"
        )

        # Standardize instruction_type
        df["instruction_type"] = (
            df["instruction_type"].astype(str).str.upper().str.strip()
        )

        # Report on issues found during coercion, but don't drop yet
        if df["price_at_signal"].isnull().any():
            print(
                f"Warning: {df['price_at_signal'].isnull().sum()} 'price_at_signal' values are not numeric and have been converted to NaN."
            )
        if df["investment_usd_at_buy"].isnull().any():
            print(
                f"Warning: {df['investment_usd_at_buy'].isnull().sum()} 'investment_usd_at_buy' values are not numeric and have been converted to NaN."
            )

        valid_instructions = ["BUY", "SELL"]
        invalid_instruction_mask = ~df["instruction_type"].isin(valid_instructions)
        if invalid_instruction_mask.any():
            print(
                f"Warning: {invalid_instruction_mask.sum()} 'instruction_type' column contains values other than 'BUY' or 'SELL'."
            )
            print("First few invalid instruction_type values:")
            for i, val in enumerate(
                df.loc[invalid_instruction_mask, "instruction_type"].head()
            ):
                print(f"  Row index {df[invalid_instruction_mask].index[i]}: '{val}'")
            print("-------------------------------------\n")

    except KeyError as e:
        print(
            f"Error: A required column was not found during data type conversion: {e}."
        )
        return None
    except Exception as e:
        print(f"An unexpected error occurred during data type preparation: {e}")
        return None

    print("\nData loaded and basic validation complete.")
    return df


def calculate_and_visualize_performance(df_original):
    """
    Calculates P&L based on investment_usd_at_buy for valid trades and generates visualizations
    for all strategies/tokens found in the original data, reporting 0 P&L if no valid trades.
    Assumes same amount is always bought, so matching is done solely based on strategy and token.
    """
    # Identify all strategies and tokens *before* cleaning
    all_strategies = df_original["strategy_name"].unique().tolist()
    all_strategy_tokens = (
        df_original[["strategy_name", "token_mint", "token_symbol"]]
        .drop_duplicates()
        .to_dict("records")
    )

    # --- Cleaning Data for P&L Calculation ---
    # Rows with NaNs or invalid instruction type in critical columns are dropped *for calculation*.
    initial_rows = len(df_original)
    # Clean for calculation AND only look at the rows for those BUY/SELL instructions
    valid_instruction_mask = df_original["instruction_type"].isin(["BUY", "SELL"])
    cleaned_df = (
        df_original.dropna(
            subset=["price_at_signal", "investment_usd_at_buy", "instruction_type"]
        )  # timestamp removed
        .loc[valid_instruction_mask]
        .copy()
    )

    rows_removed_for_pnl = initial_rows - len(cleaned_df)
    if rows_removed_for_pnl > 0:
        print(
            f"\nNote: {rows_removed_for_pnl} row(s) removed for P&L calculation due to missing/invalid price, investment amount, or instruction type."
        )

    # --- P&L Calculation Logic (using cleaned_df) ---
    # This calculates profit based on investment_usd_at_buy.
    # It assumes a BUY instruction with price_at_signal and investment_usd_at_buy
    # is followed by a SELL instruction with price_at_signal for the same token/strategy.

    # Initialize performance tracking for *all* strategies and tokens found originally
    strategy_performance = {}
    for item in all_strategy_tokens:
        strategy_name = item["strategy_name"]
        token_mint = item["token_mint"]
        token_symbol = item.get("token_symbol", "UNKNOWN_SYMBOL")

        if strategy_name not in strategy_performance:
            strategy_performance[strategy_name] = {
                "total_profit": 0,
                "trades": [],  # Stores dicts: {'token_symbol', 'profit_on_trade', 'cumulative_strategy_profit'}
                "token_profits": {},  # Stores P&L per token: token_mint -> {'symbol', 'profit', 'trade_log'}
            }
        if token_mint not in strategy_performance[strategy_name]["token_profits"]:
            strategy_performance[strategy_name]["token_profits"][token_mint] = {
                "symbol": token_symbol,
                "profit": 0,
                "trade_log": [],  # Stores dicts: {'profit_on_trade', 'cumulative_token_profit'}
            }

    # Now iterate through the *cleaned* data to calculate P&L for valid trades
    for strategy_name, strategy_df in cleaned_df.groupby("strategy_name", sort=False):

        all_closed_trades_for_strategy = []

        for token_mint, token_df in strategy_df.groupby("token_mint", sort=False):

            # Get token symbol from our prepopulated structure
            token_symbol = strategy_performance[strategy_name]["token_profits"][
                token_mint
            ].get("symbol", "UNKNOWN_SYMBOL")

            cumulative_profit_for_token = 0  # Reset for each token

            # Ensure token_profits entry exists, although prepopulation should handle this
            if token_mint not in strategy_performance[strategy_name]["token_profits"]:
                print(
                    f"Internal Error: Missing prepopulation for {strategy_name}/{token_symbol} (Mint: {token_mint})"
                )
                continue  # Should not happen with correct prepopulation

            # Track last BUY price and investment; assumes we always buy/sell same $ amount
            last_buy_price = None
            last_buy_investment = None

            # Iterate through trades for this specific token within the strategy from CLEANED data
            for _, row in token_df.iterrows():
                price = row["price_at_signal"]
                instruction = row["instruction_type"]
                investment = row["investment_usd_at_buy"]  # Get investment value

                log_identifier = f"{strategy_name}/{token_symbol} (Mint: {token_mint})"

                # These checks should mostly pass due to cleaning, but defensive coding is good
                if (
                    pd.isna(price)
                    or pd.isna(investment)
                    or instruction
                    not in [
                        "BUY",
                        "SELL",
                    ]
                ):
                    print(
                        f"Internal Warning: Found unexpected NaN/invalid data after cleaning for {log_identifier}. Skipping row."
                    )
                    continue  # This row should have been dropped by dropna/loc

                if instruction == "BUY":
                    if price <= 0:
                        print(
                            f"Warning: Skipping BUY for {log_identifier} due to non-positive buy price ({price}). Quantity calculation impossible."
                        )
                        continue
                    if last_buy_price is not None:
                        print(
                            f"Info: New BUY for {log_identifier} (Invest: ${investment:.2f}) while position open (Bought @ {last_buy_price:.8f}, Invest: ${last_buy_investment:.2f}). Updating buy info."
                        )

                    last_buy_price = price
                    last_buy_investment = investment

                elif instruction == "SELL":
                    if last_buy_price is not None:

                        sell_price = price  # Price at signal for the SELL
                        buy_price = last_buy_price
                        buy_investment = last_buy_investment

                        # Buy price zero handled in BUY block now, but defensive check
                        if buy_price <= 0:
                            print(
                                f"Internal Warning: Mismatched SELL for {log_identifier}. Corresponding BUY had non-positive price ({buy_price}). Skipping P&L calculation for this pair."
                            )
                            last_buy_price = None  # Reset state
                            last_buy_investment = None
                            continue

                        # Calculate quantity bought based on the BUY trade
                        quantity = buy_investment / buy_price

                        # Calculate profit based on the quantity traded
                        profit_on_trade = (sell_price - buy_price) * quantity

                        strategy_performance[strategy_name]["token_profits"][
                            token_mint
                        ]["profit"] += profit_on_trade
                        cumulative_profit_for_token += profit_on_trade
                        strategy_performance[strategy_name]["token_profits"][
                            token_mint
                        ]["trade_log"].append(
                            {
                                "profit_on_trade": profit_on_trade,
                                "cumulative_token_profit": cumulative_profit_for_token,
                            }
                        )

                        # Add to the list of all closed trades for this strategy
                        all_closed_trades_for_strategy.append(
                            {
                                "token_symbol": token_symbol,
                                "profit_on_trade": profit_on_trade,
                                "buy_price": buy_price,
                                "sell_price": sell_price,
                                "quantity": quantity,
                                "investment_usd": buy_investment,
                                "instruction_type": instruction,  # Added this back in!
                                # Removed timestamp
                            }
                        )

                        last_buy_price = None  # Close position
                        last_buy_investment = None
                    else:
                        # Selling without a prior valid BUY in the cleaned data
                        print(
                            f"Warning: SELL instruction for {log_identifier} without a prior valid BUY. Ignoring trade for P&L."
                        )

            # Note any open positions at the end of the data for this token in the cleaned data
            if last_buy_price is not None:
                # Use the token symbol already determined for this mint
                print(
                    f"Note: Open position for {strategy_name}/{token_symbol} (Mint: {token_mint}) bought at {last_buy_price:.8f} (Invest: ${last_buy_investment:.2f}). Not included in realized P&L."
                )

        # --- DEBUGGING PRINT: SHOW HIGHMULTIPLY TRADES (if any) ---
        if strategy_name == "highmultiply":
            print("\n--- DEBUG: Highmultiply Trades (AFTER cleaning) ---")
            if all_closed_trades_for_strategy:
                for trade in all_closed_trades_for_strategy:
                    print(
                        f"  {trade['instruction_type']} {trade['token_symbol']}: Buy=${trade['buy_price']:.8f}, Sell=${trade['sell_price']:.8f}, Quantity={trade['quantity']:.8f}, Invest=${trade['investment_usd']:.2f}, Profit=${trade['profit_on_trade']:.2f}"
                    )

                # Quick check for value consistency (Buys vs Sells)
                total_buy_investment = sum(
                    trade["investment_usd"] for trade in all_closed_trades_for_strategy
                )
                total_sell_proceeds = sum(
                    trade["sell_price"] * trade["quantity"]
                    for trade in all_closed_trades_for_strategy
                )
                print(
                    f"  DEBUG: Total Invested (BUYs): ${total_buy_investment:.2f}, Total Proceeds from SELLs: ${total_sell_proceeds:.2f}"
                )

            else:
                print("  No closed trades found for highmultiply AFTER cleaning.")

        # --- Post-processing for the current strategy ---
        # After processing all tokens for the strategy from the cleaned data,
        # sort all its closed trades by timestamp and calculate cumulative profit.

        # Assign the calculated total profit and trade list to the strategy_performance dict
        # This will overwrite the initial 0 values for strategies that had valid trades
        # Strategies with no valid trades will retain their initial 0 profit and empty trade list
        strategy_performance[strategy_name]["trades"] = all_closed_trades_for_strategy
        strategy_performance[strategy_name]["total_profit"] = 0  # Re-initialize to zero
        for trade in all_closed_trades_for_strategy:
            strategy_performance[strategy_name]["total_profit"] += trade[
                "profit_on_trade"
            ]

    # --- Visualization ---

    # Overall Strategy Performance (Total Profit Bar Chart)
    print("\n--- Overall Strategy Performance (Realized P&L in USD) ---")
    print(
        "Note: P&L is calculated as sell_price - buy_price (profit/loss per unit of token)."
    )
    print("The 'investment_usd_at_buy' column is not used in this calculation.")

    total_profits_data = []
    # Iterate through the keys of strategy_performance which was pre-populated from the *original* DataFrame
    # This ensures ALL strategies appear in the bar chart data.
    for strategy in all_strategies:
        # Use .get to safely retrieve data, defaulting to a structure that represents 0 profit if strategy
        # didn't end up in strategy_performance (though prepopulation should prevent this)
        perf_data = strategy_performance.get(
            strategy, {"total_profit": 0, "token_profits": {}}
        )
        total_profits_data.append(
            {"Strategy": strategy, "Total Profit": perf_data["total_profit"]}
        )

        # Print individual strategy/token results with 2 decimal places for USD
        print(
            f"Strategy: {strategy}, Total Realized Profit: ${perf_data['total_profit']:.2f}"
        )

        # Print token breakdown ONLY for strategies that had at least one valid trade log entry
        if perf_data.get("token_profits"):
            tokens_with_profit_data = {
                k: v
                for k, v in perf_data["token_profits"].items()
                if v.get("trade_log") and len(v["trade_log"]) > 0
            }

            if tokens_with_profit_data:
                sorted_token_profits = sorted(
                    tokens_with_profit_data.items(),
                    key=lambda item: item[1]["profit"],
                    reverse=True,
                )
                for token_mint, token_data in sorted_token_profits:
                    # Format to 2 decimal places for USD profit
                    token_profit = token_data.get("profit", 0)
                    print(
                        f"  Token: {token_data.get('symbol', 'N/A')} ({token_mint}), Profit: ${token_profit:.2f}"
                    )

                    # Calculate gains and losses (now displayed)
                    if token_profit >= 0:
                        print(f"    Total Gain: ${token_profit:.2f}")
                        print("    Total Loss: $0.00")
                    else:
                        print("    Total Gain: $0.00")
                        print(f"    Total Loss: ${abs(token_profit):.2f}")

    if total_profits_data:
        profit_df_viz = pd.DataFrame(total_profits_data)

        if not profit_df_viz.empty:
            profit_df_viz = profit_df_viz.sort_values(
                by="Total Profit", ascending=False
            )
            plt.figure(figsize=(12, max(6, len(profit_df_viz) * 0.5)))
            profit_df_viz = profit_df_viz.set_index("Strategy")

            colors = [
                "green" if p >= 0 else "red" for p in profit_df_viz["Total Profit"]
            ]

            sns.barplot(
                x="Total Profit",
                y=profit_df_viz.index,
                data=profit_df_viz,
                palette=colors,
                dodge=False,
            )
            plt.title("Total Realized Profit by Strategy (USD)")
            plt.xlabel("Total Realized Profit (USD)")
            plt.ylabel("Strategy Name")
            plt.tight_layout()
            plt.show()
    else:
        print("No strategy data available to plot overall performance.")

    # --- Strategy Performance Over Trades (New Section) ---
    for strategy_name in all_strategies:
        trades = strategy_performance.get(strategy_name, {}).get("trades", [])

        if not trades:
            print(f"\nNo trades to plot for strategy: {strategy_name}")
            continue

        # Create a Pandas DataFrame for the trades
        trades_df = pd.DataFrame(trades)

        # Calculate cumulative profit
        trades_df["cumulative_profit"] = trades_df["profit_on_trade"].cumsum()

        # Create the plot
        plt.figure(figsize=(12, 6))
        plt.plot(
            range(len(trades_df)),
            trades_df["cumulative_profit"],
            marker="o",
            linestyle="-",
        )  # Changed x-axis to be trade number

        plt.title(f"Strategy Performance Over Trades: {strategy_name}")
        plt.xlabel("Trade Number")  # Changed label to 'Trade Number'
        plt.ylabel("Cumulative Profit (USD)")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    # P&L per Token within each Strategy (Bar chart + Cumulative line plots)
    # Iterate through all strategies found initially, but only plot token data if it exists
    for strategy_name in all_strategies:  # Iterate through ALL strategies
        data = strategy_performance.get(
            strategy_name, {}
        )  # Get performance data, default to empty if not found

        token_pnl_data_for_viz = []
        if data.get("token_profits"):
            # Filter to only include tokens that had closed trades for this strategy
            tokens_with_trade_logs = {
                k: v
                for k, v in data["token_profits"].items()
                if v.get("trade_log") and len(v["trade_log"]) > 0
            }

            if tokens_with_trade_logs:
                for token_mint, token_info in tokens_with_trade_logs.items():
                    token_pnl_data_for_viz.append(
                        {
                            "token_symbol": token_info["symbol"],
                            "token_mint": token_mint,
                            "profit": token_info["profit"],
                            "trades_df": pd.DataFrame(token_info["trade_log"]),
                        }
                    )

        if not token_pnl_data_for_viz:
            continue  # Skip plotting for this strategy if no tokens had valid closed trades

        print(
            f"\n--- Token P&L for Strategy: {strategy_name} (Realized P&L in USD) ---"
        )

        # Bar chart for total P&L per token in this strategy
        token_summary_df_viz = pd.DataFrame(
            token_pnl_data_for_viz
        )  # Directly use the list of dicts

        if not token_summary_df_viz.empty:
            token_summary_df_viz = token_summary_df_viz.sort_values(
                "profit", ascending=False
            )
            plt.figure(figsize=(10, max(5, len(token_summary_df_viz) * 0.4)))
            token_summary_df_viz = token_summary_df_viz.set_index(
                "token_symbol"
            )  # Use symbol as index

            colors = [
                "green" if p >= 0 else "red" for p in token_summary_df_viz["profit"]
            ]

            sns.barplot(
                x="profit",
                y=token_summary_df_viz.index,
                data=token_summary_df_viz,
                palette=colors,
                dodge=False,
            )
            plt.title(f"Total Profit per Token for Strategy: {strategy_name} (USD)")
            plt.xlabel("Total Realized Profit (USD)")
            plt.ylabel("Token Symbol")
            plt.tight_layout()
            plt.show()

        # Cumulative P&L plots per token for this strategy
        num_tokens_plot = len(token_pnl_data_for_viz)
        if num_tokens_plot > 0:
            cols_token = min(2, num_tokens_plot)
            rows_token = (num_tokens_plot + cols_token - 1) // cols_token

            fig_token, axes_token = plt.subplots(
                rows_token, cols_token, figsize=(15, 5 * rows_token), squeeze=False
            )
            axes_token = axes_token.flatten()

            plot_idx_token = 0
            for tpnl_viz in token_pnl_data_for_viz:
                df_token_trades_viz = tpnl_viz["trades_df"]
                if not df_token_trades_viz.empty:
                    x_token_values = range(len(df_token_trades_viz))  # Use trade count
                    axes_token[plot_idx_token].plot(
                        x_token_values,
                        df_token_trades_viz["cumulative_token_profit"],
                        marker=".",
                        linestyle="-",
                    )
                    axes_token[plot_idx_token].set_title(
                        f"Token: {tpnl_viz['token_symbol']} ({tpnl_viz['token_mint']}) (USD)"
                    )
                    axes_token[plot_idx_token].set_xlabel("Trade Count")  # Trade count
                    axes_token[plot_idx_token].set_ylabel("Cumulative Profit (USD)")
                    axes_token[plot_idx_token].grid(True)

                    plot_idx_token += 1

            for i in range(plot_idx_token, len(axes_token)):
                fig_token.delaxes(axes_token[i])

            if plot_idx_token > 0:
                plt.tight_layout(rect=[0, 0, 1, 0.96])
                plt.suptitle(
                    f"Cumulative Profit per Token for Strategy: {strategy_name} (USD)",
                    fontsize=16,
                )
                plt.show()


if __name__ == "__main__":

    # You can uncomment the lines below and hardcode a path for testing if you prefer
    # csv_file_path = "/path/to/your/trades.csv"

    # If not hardcoded, prompt the user
    if "csv_file_path" not in locals():
        csv_file_path = input("Please enter the path to your CSV file: ")

    main_df = load_and_validate_data(csv_file_path)

    if main_df is not None:
        if main_df.empty:
            print(
                "\nLoaded data is empty or contains only headers. No trades to process."
            )
        else:
            # calculate_and_visualize_performance handles data cleaning and then calculates/visualizes.
            calculate_and_visualize_performance(main_df)
    else:
        print(
            "\nCould not load or process the data due to errors listed above. Exiting."
        )
