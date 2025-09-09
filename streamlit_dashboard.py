# streamlit_dashboard.py
import json
import os
import time
from datetime import datetime, timezone

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# --- Configuration ---
# SIMULATION_STATE_FILE = "simulationstate_instructor_v2.json" # Not used directly in this version
SIMULATED_TRADES_LOG_FILE = "sent_instructions_log_v2.csv"
STRATEGIES_JSON_UPLOAD_KEY_DASH = "strategiesfile.json_v3"  # Incremented key
UI_REFRESH_INTERVAL_SECONDS = 2


# --- Helper Functions ---
def parse_datetime_utc_st(dt_str):
    if pd.isna(dt_str):
        return None
    if isinstance(dt_str, (datetime, pd.Timestamp)):
        dt_obj = dt_str.to_pydatetime() if isinstance(dt_str, pd.Timestamp) else dt_str
        if dt_obj.tzinfo is None:
            return dt_obj.replace(tzinfo=timezone.utc)
        return dt_obj.astimezone(timezone.utc)
    try:
        # Attempt to parse, handling potential extra characters like timezone info
        return pd.to_datetime(dt_str, errors="coerce").tz_convert("UTC")
    except Exception:
        try:  # Fallback for already UTC aware but not pd.Timestamp
            dt_obj = datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
            if dt_obj.tzinfo is None:
                return dt_obj.replace(tzinfo=timezone.utc)
            return dt_obj.astimezone(timezone.utc)
        except:
            return None


@st.cache_data(ttl=UI_REFRESH_INTERVAL_SECONDS * 0.8)
def load_simulated_trades_from_log():
    if not os.path.exists(SIMULATED_TRADES_LOG_FILE):
        return pd.DataFrame()
    try:
        raw_df = pd.read_csv(SIMULATED_TRADES_LOG_FILE)
        if raw_df.empty:
            return pd.DataFrame()

        # Ensure timestamp_utc is datetime
        raw_df["timestamp_utc"] = raw_df["timestamp_utc"].apply(parse_datetime_utc_st)
        raw_df = raw_df.sort_values(by=["token_mint", "strategy_name", "timestamp_utc"])

        buy_instructions = raw_df[raw_df["instruction_type"] == "BUY"].copy()
        sell_instructions = raw_df[raw_df["instruction_type"] == "SELL"].copy()

        processed_trades = []

        for _, buy_row in buy_instructions.iterrows():
            # Find the earliest corresponding sell instruction for this token & strategy occurring after the buy
            # And that has not already been matched to an earlier buy for the same token/strategy

            # For simplicity in this example, we'll find the *first* sell after the buy.
            # A more robust system might need to track instruction_ids or use a "sold" flag on buy_rows
            # if multiple buys of the same token/strategy can be open.
            # For now, assume one open trade per token/strategy.

            potential_sells = sell_instructions[
                (sell_instructions["token_mint"] == buy_row["token_mint"])
                & (sell_instructions["strategy_name"] == buy_row["strategy_name"])
                & (sell_instructions["timestamp_utc"] > buy_row["timestamp_utc"])
            ].sort_values(by="timestamp_utc")

            trade_data = {
                "instruction_id_buy": buy_row["instruction_id"],
                "strategy_name": buy_row["strategy_name"],
                "base_strategy_type": buy_row.get(
                    "base_strategy_type"
                ),  # Use .get for optional columns
                "token_mint": buy_row["token_mint"],
                "token_symbol": buy_row.get("token_symbol"),
                "buy_time": buy_row["timestamp_utc"],
                "buy_price": buy_row["price_at_signal"],
                "investment_usd": buy_row.get(
                    "investment_usd_at_buy", 0.0
                ),  # Default if missing
                "sell_time": pd.NaT,
                "sell_price": np.nan,
                "pnl_usd": np.nan,
                "exit_reason": "OPEN",
                "details_buy": buy_row.get("details"),
                "details_sell": None,
                "graduated_at": pd.NaT,  # Add if you have graduation info elsewhere
            }

            if not potential_sells.empty:
                sell_row = potential_sells.iloc[0]
                trade_data["sell_time"] = sell_row["timestamp_utc"]
                trade_data["sell_price"] = sell_row["price_at_signal"]

                # PNL Calculation (Simplified: assumes full investment sold at sell_price)
                # A more accurate PNL would consider the number of tokens bought and sold.
                # investment_usd is from the buy row.
                if (
                    pd.notna(trade_data["buy_price"])
                    and trade_data["buy_price"] > 0
                    and pd.notna(trade_data["sell_price"])
                    and pd.notna(trade_data["investment_usd"])
                ):

                    tokens_bought = (
                        trade_data["investment_usd"] / trade_data["buy_price"]
                    )
                    sell_value_usd = tokens_bought * trade_data["sell_price"]
                    trade_data["pnl_usd"] = (
                        sell_value_usd - trade_data["investment_usd"]
                    )
                else:
                    trade_data["pnl_usd"] = 0.0  # Or np.nan if prices are invalid

                # Extract exit reason from sell details
                try:
                    sell_details = (
                        json.loads(sell_row["details"])
                        if pd.notna(sell_row["details"])
                        and isinstance(sell_row["details"], str)
                        else {}
                    )
                    trade_data["exit_reason"] = sell_details.get(
                        "message", "SELL_SIGNAL"
                    ).replace("Sell: ", "")
                    trade_data["details_sell"] = sell_row["details"]
                except json.JSONDecodeError:
                    trade_data["exit_reason"] = "SELL_ERROR_DETAILS"
                    trade_data["details_sell"] = sell_row["details"]

                # Mark this sell as "used" to prevent re-matching (important for more complex scenarios)
                # For this simple version, we just take the first sell. If your data can have
                # multiple buys before a sell for the same token/strategy, you'll need a more robust matching.
                # Example: sell_instructions.drop(sell_row.name, inplace=True) # if you want to consume sells

            processed_trades.append(trade_data)

        if not processed_trades:
            return pd.DataFrame()

        df = pd.DataFrame(processed_trades)
        # Ensure correct dtypes for sorting and display
        for col in ["buy_time", "sell_time", "graduated_at"]:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)

        df = df.sort_values(
            by=["sell_time", "buy_time"], ascending=[False, False], na_position="first"
        )
        return df

    except pd.errors.EmptyDataError:
        st.warning("Trade log file is empty.")
        return pd.DataFrame()
    except Exception as e:
        st.error(
            f"Error loading/processing trade log '{SIMULATED_TRADES_LOG_FILE}': {e}"
        )
        import traceback

        st.error(traceback.format_exc())
        return pd.DataFrame()


# Using calculate_live_metrics_from_trades instead of loading PNL summary directly from state file
def calculate_live_metrics_from_trades(trades_df, selected_strategy_names_calc=None):
    summary_calc = {}
    if trades_df.empty:
        return summary_calc

    relevant_trades_df = trades_df.copy()
    if (
        selected_strategy_names_calc
        and isinstance(selected_strategy_names_calc, list)
        and len(selected_strategy_names_calc) > 0
    ):
        if "strategy_name" in relevant_trades_df.columns:
            relevant_trades_df = relevant_trades_df[
                relevant_trades_df["strategy_name"].isin(selected_strategy_names_calc)
            ]
        else:  # Should not happen if trades_df is processed correctly
            return summary_calc
    elif "strategy_name" not in relevant_trades_df.columns:  # Should not happen
        return summary_calc

    unique_strat_names_to_calc = relevant_trades_df["strategy_name"].unique()

    for strat_name_calc in unique_strat_names_to_calc:
        strat_trades_calc = relevant_trades_df[
            relevant_trades_df["strategy_name"] == strat_name_calc
        ]
        if strat_trades_calc.empty:
            continue

        # 'exit_reason' is now directly in the processed trades_df
        closed_trades_calc = strat_trades_calc[
            strat_trades_calc["exit_reason"] != "OPEN"
        ].copy()

        pnl_calc = 0.0
        num_closed_trades_calc = 0
        wins_calc = 0
        win_rate_calc = 0.0
        open_positions_count_calc = len(
            strat_trades_calc[strat_trades_calc["exit_reason"] == "OPEN"]
        )

        if not closed_trades_calc.empty and "pnl_usd" in closed_trades_calc.columns:
            # Filter out NaNs from pnl_usd before summing, as open trades will have NaN PNL
            valid_pnl_closed = closed_trades_calc[
                pd.notna(closed_trades_calc["pnl_usd"])
            ]
            if not valid_pnl_closed.empty:
                pnl_calc = valid_pnl_closed["pnl_usd"].sum()
                num_closed_trades_calc = len(
                    valid_pnl_closed
                )  # Count only trades with valid PNL
                wins_calc = len(valid_pnl_closed[valid_pnl_closed["pnl_usd"] > 0])
                win_rate_calc = (
                    (wins_calc / num_closed_trades_calc * 100)
                    if num_closed_trades_calc > 0
                    else 0.0
                )

        summary_calc[strat_name_calc] = {
            "total_pnl": pnl_calc,
            "trades_count": num_closed_trades_calc,
            "wins": wins_calc,
            "win_rate": win_rate_calc,
            "open_positions": open_positions_count_calc,
        }
    return summary_calc


st.set_page_config(layout="wide", page_title="Real-time Strategy Simulation")
st.title("📈 Real-time Crypto Strategy Simulation Dashboard")

# --- Session State Initialization ---
if "loaded_strategies_for_ui_display" not in st.session_state:
    st.session_state.loaded_strategies_for_ui_display = []
if "selected_strategies_for_plot" not in st.session_state:
    st.session_state.selected_strategies_for_plot = []
if "trades_log_df_ui" not in st.session_state:
    st.session_state.trades_log_df_ui = pd.DataFrame()
if "last_uploaded_filename_dash" not in st.session_state:
    st.session_state.last_uploaded_filename_dash = None

# --- UI Elements ---
st.sidebar.header("Display Configuration")
uploaded_file_ui = st.sidebar.file_uploader(
    "Upload Strategies JSON (for names & discovered stats)",
    type="json",
    key=STRATEGIES_JSON_UPLOAD_KEY_DASH,
)
uploaded_strategies_summary_placeholder = st.sidebar.empty()

# --- Strategies JSON Upload Logic (largely unchanged, ensure it handles cases where strategies_data_ui might be empty) ---
if uploaded_file_ui is not None:
    current_uploaded_filename = uploaded_file_ui.name
    if (
        current_uploaded_filename != st.session_state.get("last_uploaded_filename_dash")
        or not st.session_state.loaded_strategies_for_ui_display  # Force reload if current list is empty
    ):
        uploaded_file_ui.seek(0)
        try:
            strategies_data_ui = json.load(uploaded_file_ui)
            # Validate structure
            if not isinstance(strategies_data_ui, list) or (
                strategies_data_ui
                and not all(isinstance(item, dict) for item in strategies_data_ui)
            ):
                st.sidebar.error(
                    "Uploaded JSON is not a list of strategy objects or is malformed."
                )
                st.session_state.loaded_strategies_for_ui_display = (
                    []
                )  # Clear if malformed
            else:
                st.session_state.loaded_strategies_for_ui_display = strategies_data_ui
                st.sidebar.success(
                    f"Processed {len(strategies_data_ui)} strategies from {current_uploaded_filename}"
                )
                st.session_state.last_uploaded_filename_dash = current_uploaded_filename
                # This part re-renders the uploaded strategies. Keep as is.
                with uploaded_strategies_summary_placeholder.container():
                    st.markdown("---")
                    st.subheader("Uploaded Strategies (Discovered Stats):")
                    if strategies_data_ui:  # Check if list is not empty
                        for i, strat_info in enumerate(strategies_data_ui):
                            name = strat_info.get("name_descriptive", f"Strat {i+1}")
                            base_type = strat_info.get("base_strategy_type", "N/A")
                            perf_metrics = strat_info.get("performance_metrics", {})
                            pnl = perf_metrics.get("total_pnl_usd", 0)
                            win_rate = perf_metrics.get("win_rate", 0)
                            trades = perf_metrics.get("trades_count", 0)
                            st.markdown(
                                f"**{name}** (`{base_type}`): *Disc. PNL:* `${pnl:,.0f}`, *WR:* `{win_rate:.1f}%`, *Tr:* `{trades}`"
                            )
                    else:
                        st.write(
                            "No strategies found in the uploaded JSON or JSON was empty."
                        )
                    st.markdown("---")

                # Update multiselect options and default selection
                if st.session_state.loaded_strategies_for_ui_display:
                    new_options = [
                        s.get("name_descriptive", f"S{i}")
                        for i, s in enumerate(
                            st.session_state.loaded_strategies_for_ui_display
                        )
                        if isinstance(s, dict)  # Ensure 's' is a dict
                    ]
                    # Preserve selection if possible, otherwise pick first few
                    current_selection = st.session_state.get(
                        "selected_strategies_for_plot", []
                    )
                    valid_new_selection = [
                        opt for opt in current_selection if opt in new_options
                    ]
                    if not valid_new_selection and new_options:
                        st.session_state.selected_strategies_for_plot = new_options[
                            : min(3, len(new_options))
                        ]
                    elif valid_new_selection:
                        st.session_state.selected_strategies_for_plot = (
                            valid_new_selection
                        )
                    else:  # No new options, clear selection
                        st.session_state.selected_strategies_for_plot = []

                else:  # No strategies loaded from JSON
                    st.session_state.selected_strategies_for_plot = []
                st.rerun()  # Rerun to update multiselect with new options/defaults

        except json.JSONDecodeError as e_json:
            st.sidebar.error(f"Error decoding JSON: {e_json}")
            st.session_state.loaded_strategies_for_ui_display = []  # Clear on error
            uploaded_strategies_summary_placeholder.empty()
        except Exception as e:
            st.sidebar.error(f"Error processing file: {e}")
            st.session_state.loaded_strategies_for_ui_display = []  # Clear on error
            uploaded_strategies_summary_placeholder.empty()
elif (
    st.session_state.loaded_strategies_for_ui_display
):  # Re-display if already loaded (no new upload)
    with uploaded_strategies_summary_placeholder.container():
        st.markdown("---")
        st.subheader("Uploaded Strategies (Discovered Stats - Cached):")
        if st.session_state.loaded_strategies_for_ui_display:
            for i, strat_info in enumerate(
                st.session_state.loaded_strategies_for_ui_display
            ):
                name = strat_info.get("name_descriptive", f"Strat {i+1}")
                base_type = strat_info.get("base_strategy_type", "N/A")
                perf_metrics = strat_info.get("performance_metrics", {})
                pnl = perf_metrics.get("total_pnl_usd", 0)
                win_rate = perf_metrics.get("win_rate", 0)
                trades = perf_metrics.get("trades_count", 0)
                st.markdown(
                    f"**{name}** (`{base_type}`): *Disc. PNL:* `${pnl:,.0f}`, *WR:* `{win_rate:.1f}%`, *Tr:* `{trades}`"
                )
        else:
            st.write(
                "No strategies loaded (cache)."
            )  # Should not happen if outer if is true
        st.markdown("---")

# --- Strategy Selector Logic ---
temp_trades_log_options_df = load_simulated_trades_from_log()  # Load processed trades
live_strategy_names_from_log_list = []
if (
    not temp_trades_log_options_df.empty
    and "strategy_name" in temp_trades_log_options_df.columns
):
    live_strategy_names_from_log_list = sorted(
        list(temp_trades_log_options_df["strategy_name"].unique())
    )

# Determine options for the multiselect: prioritize from JSON, fallback to log
if st.session_state.loaded_strategies_for_ui_display:
    final_selector_options_list = sorted(
        list(
            set(
                [
                    s.get("name_descriptive", f"S{i}")
                    for i, s in enumerate(
                        st.session_state.loaded_strategies_for_ui_display
                    )
                    if isinstance(s, dict)
                ]
                + live_strategy_names_from_log_list  # Combine and unique
            )
        )
    )
else:
    final_selector_options_list = live_strategy_names_from_log_list

if not final_selector_options_list:  # If still no options
    final_selector_options_list = ["Waiting for data..."]

current_selection_in_state_list = st.session_state.get(
    "selected_strategies_for_plot", []
)
# Ensure default selection is valid against current options
valid_default_selection_list = [
    s for s in current_selection_in_state_list if s in final_selector_options_list
]

if (
    not valid_default_selection_list
    and final_selector_options_list
    and final_selector_options_list[0] != "Waiting for data..."
):
    valid_default_selection_list = final_selector_options_list[
        : min(3, len(final_selector_options_list))
    ]

selected_strategies_sidebar_list = st.sidebar.multiselect(
    "Select Strategies to View Live PNL:",
    options=final_selector_options_list,
    default=valid_default_selection_list,
    key="strat_selector_dashboard_v10",  # Incremented key
)

# Update session state if selection changes, then rerun
if selected_strategies_sidebar_list != st.session_state.get(
    "selected_strategies_for_plot"
):
    st.session_state.selected_strategies_for_plot = selected_strategies_sidebar_list
    st.rerun()

if (
    not final_selector_options_list
    or final_selector_options_list[0] == "Waiting for data..."
):
    if uploaded_file_ui is None:  # Only show if no file uploaded, to avoid redundancy
        st.sidebar.info(
            "Upload strategies JSON or ensure listener is running & has trades."
        )


pnl_metrics_placeholder_ui = st.empty()
pnl_graph_placeholder_ui = st.empty()
trades_log_placeholder_ui = st.expander("Live Simulated Trades Log", expanded=True)

# --- Main Loop ---
while True:
    st.session_state.trades_log_df_ui = (
        load_simulated_trades_from_log()
    )  # This now returns processed trades
    selected_names_for_display_final_list = st.session_state.get(
        "selected_strategies_for_plot", []
    )

    # Calculate metrics based on the processed trades_log_df_ui
    live_pnl_summary_data_ui = calculate_live_metrics_from_trades(
        st.session_state.trades_log_df_ui, selected_names_for_display_final_list
    )

    with pnl_metrics_placeholder_ui.container():
        st.subheader("Live Strategy Performance")
        display_pnl_summary_ui_live = (
            {
                k: v
                for k, v in live_pnl_summary_data_ui.items()
                if k in selected_names_for_display_final_list
            }
            if selected_names_for_display_final_list
            else live_pnl_summary_data_ui
        )

        if not display_pnl_summary_ui_live:
            st.info("No live simulation data or no strategies selected.")
        else:
            num_metrics_cols_ui_live = max(1, len(display_pnl_summary_ui_live))
            cols_metrics_ui_live = st.columns(num_metrics_cols_ui_live)
            for col_idx_metrics_ui_live, (
                strat_name_metric_ui_live,
                metrics_data_ui_live,
            ) in enumerate(display_pnl_summary_ui_live.items()):
                pnl_metric_ui_live = metrics_data_ui_live.get("total_pnl", 0)
                trades_metric_ui_live = metrics_data_ui_live.get("trades_count", 0)
                wins_metric_ui_live = metrics_data_ui_live.get("wins", 0)
                # Win rate already calculated in calculate_live_metrics_from_trades
                win_rate_metric_ui_live = metrics_data_ui_live.get("win_rate", 0)
                pnl_color_metric_ui_live = (
                    "green"
                    if pnl_metric_ui_live > 0
                    else "red" if pnl_metric_ui_live < 0 else "gray"
                )
                open_pos_ui_live = metrics_data_ui_live.get("open_positions", 0)

                with cols_metrics_ui_live[
                    col_idx_metrics_ui_live % num_metrics_cols_ui_live
                ]:
                    st.markdown(
                        f"**{strat_name_metric_ui_live[:25]}**"
                    )  # Truncate long names
                    st.markdown(
                        f"<font color='{pnl_color_metric_ui_live}'>PNL: ${pnl_metric_ui_live:,.2f}</font>",
                        unsafe_allow_html=True,
                    )
                    st.metric(
                        label="Win Rate",
                        value=f"{win_rate_metric_ui_live:.1f}%",
                        delta=(
                            f"{wins_metric_ui_live}/{trades_metric_ui_live} trades"
                            if trades_metric_ui_live > 0
                            else "0 trades"
                        ),
                    )
                    if open_pos_ui_live > 0:
                        st.caption(f"{open_pos_ui_live} open")

    # --- PNL Graph (remains largely the same, ensure it uses processed df) ---
    with pnl_graph_placeholder_ui.container():
        fig_pnl_ui_live, ax_pnl_ui_live = plt.subplots(figsize=(16, 7))
        plotted_anything_pnl_ui_live = False
        if (
            not st.session_state.trades_log_df_ui.empty
            and selected_names_for_display_final_list
        ):
            for strat_name_plot_ui_live in selected_names_for_display_final_list:
                # Filter for the current strategy and *closed* trades (sell_time is not NaT)
                strat_trades_plot_ui_live = st.session_state.trades_log_df_ui[
                    (
                        st.session_state.trades_log_df_ui["strategy_name"]
                        == strat_name_plot_ui_live
                    )
                    & (
                        pd.notna(st.session_state.trades_log_df_ui["sell_time"])
                    )  # Key: ensure sell_time exists
                ].copy()

                if not strat_trades_plot_ui_live.empty:
                    # Ensure sell_time is datetime and sort
                    strat_trades_plot_ui_live["sell_time"] = pd.to_datetime(
                        strat_trades_plot_ui_live["sell_time"],
                        errors="coerce",
                        utc=True,
                    )
                    strat_trades_plot_ui_live = strat_trades_plot_ui_live.sort_values(
                        by="sell_time"
                    )

                    # Calculate cumulative PNL for this strategy's closed trades
                    strat_trades_plot_ui_live["cumulative_pnl"] = (
                        strat_trades_plot_ui_live["pnl_usd"].cumsum()
                    )

                    if not strat_trades_plot_ui_live.empty:
                        ax_pnl_ui_live.plot(
                            strat_trades_plot_ui_live["sell_time"],
                            strat_trades_plot_ui_live["cumulative_pnl"],
                            label=f"{strat_name_plot_ui_live[:25]} PNL",  # Truncate name
                            marker=".",
                            markersize=3,
                            linewidth=1,
                        )
                        plotted_anything_pnl_ui_live = True

        if plotted_anything_pnl_ui_live:
            ax_pnl_ui_live.set_title(
                "Live Cumulative PNL Over Time (Selected Strategies)", fontsize=14
            )
            ax_pnl_ui_live.set_xlabel("Time (Trade Sell Time)", fontsize=10)
            ax_pnl_ui_live.set_ylabel("Cumulative PNL (USD)", fontsize=10)
            ax_pnl_ui_live.xaxis.set_major_formatter(
                mdates.DateFormatter("%H:%M:%S")
            )  # Show H:M:S
            plt.setp(ax_pnl_ui_live.get_xticklabels(), rotation=25, ha="right")
            ax_pnl_ui_live.legend(fontsize=8)
            ax_pnl_ui_live.grid(True, linestyle="--", alpha=0.6)
            plt.tight_layout()
            st.pyplot(fig_pnl_ui_live)
        else:
            st.info(
                "No PNL data to plot: No closed trades for selected strategies or no selection."
            )
        plt.close(fig_pnl_ui_live)  # Explicitly close plot to free memory

    # --- Trades Log Display (use processed df) ---
    with trades_log_placeholder_ui:
        st.subheader("Simulated Trade Log (Newest First - Max 30 Shown)")
        if not st.session_state.trades_log_df_ui.empty:
            display_df_trades_ui_live = st.session_state.trades_log_df_ui.copy()
            # Define columns to display from the *processed* DataFrame
            cols_to_display_ui_live = [
                "buy_time",
                "token_symbol",
                "buy_price",
                "sell_time",
                "sell_price",
                "pnl_usd",
                "exit_reason",
                "strategy_name",
            ]
            # Ensure only existing columns are selected
            actual_cols_to_display_ui_live = [
                col
                for col in cols_to_display_ui_live
                if col in display_df_trades_ui_live.columns
            ]
            display_df_trades_subset_ui_live = display_df_trades_ui_live[
                actual_cols_to_display_ui_live
            ]

            # Format datetime columns for display
            for col_time_ui_live in ["buy_time", "sell_time"]:
                if (
                    col_time_ui_live in display_df_trades_subset_ui_live.columns
                    and pd.api.types.is_datetime64_any_dtype(
                        display_df_trades_subset_ui_live[col_time_ui_live]
                    )
                ):
                    # Use .loc to avoid SettingWithCopyWarning
                    display_df_trades_subset_ui_live.loc[:, col_time_ui_live] = (
                        display_df_trades_subset_ui_live[col_time_ui_live].dt.strftime(
                            "%H:%M:%S"
                        )
                    )
                elif (
                    col_time_ui_live in display_df_trades_subset_ui_live.columns
                ):  # Fallback for non-datetime
                    display_df_trades_subset_ui_live.loc[:, col_time_ui_live] = (
                        display_df_trades_subset_ui_live[col_time_ui_live]
                        .astype(str)
                        .replace("NaT", "OPEN")
                    )

            # Format PNL for display
            if "pnl_usd" in display_df_trades_subset_ui_live.columns:
                display_df_trades_subset_ui_live.loc[:, "pnl_usd"] = (
                    display_df_trades_subset_ui_live["pnl_usd"].map(
                        lambda x: f"${x:,.2f}" if pd.notnull(x) else ""
                    )
                )

            st.dataframe(
                display_df_trades_subset_ui_live.head(30),
                height=400,
                use_container_width=True,
            )
        else:
            st.info("No simulated trades recorded yet.")

    time.sleep(UI_REFRESH_INTERVAL_SECONDS)
    st.rerun()
