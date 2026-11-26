import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import logic

# Must be the first Streamlit call in the script.
st.set_page_config(page_title="Olist · Multi-Seller Satisfaction", layout="wide")


@st.cache_data
def get_orders() -> pd.DataFrame:
    """Load the Olist comparable population once and reuse it across reruns."""
    return logic.load_orders()


start = time.perf_counter()
orders = get_orders()
load_seconds = time.perf_counter() - start

st.session_state.reruns = st.session_state.get("reruns", 0) + 1
st.session_state.filters_version = st.session_state.get("filters_version", 0)
v = st.session_state.filters_version

available_months = sorted(orders["purchase_month"].unique().tolist())
available_states = sorted(orders["customer_state"].dropna().unique().tolist())

# --- Sidebar: filters driving the analysis (Part 5) ---
with st.sidebar:
    st.header("Filters")

    delivery_mode = st.radio(
        "Delivery timing",
        options=logic.DELIVERY_MODES,
        index=0,  # Default: "On-time only" (directly matches the brief)
        key=f"delivery_mode_{v}",
        help=(
            "Defaults to on-time orders to isolate the multi-item and multi-seller effect "
            "from delivery delays. Switch to compare with all delivered or late orders."
        ),
    )

    months = st.select_slider(
        "Purchase period",
        options=available_months,
        value=(available_months[0], available_months[-1]),
        key=f"months_{v}",
        help="Comparable full-volume months (2017-01 to 2018-08), inclusive.",
    )

    states = st.multiselect(
        "Customer states",
        options=available_states,
        default=[],
        placeholder=f"All states ({len(available_states)})",
        key=f"states_{v}",
        help="Leave empty to include all Brazilian states, or filter to check geographic persistence.",
    )

    price_tiers = st.multiselect(
        "Order price tier (items value)",
        options=logic.PRICE_TIERS,
        default=[],
        placeholder="All price tiers",
        key=f"price_tiers_{v}",
        help=(
            "Controls for order value (package weight is not available in this dataset). "
            "Leave empty to include all price ranges."
        ),
    )

    if st.button("Reset filters", width="stretch"):
        st.session_state.filters_version += 1
        st.rerun()

    st.divider()
    st.subheader("About")
    st.write(
        "Interactive version of the Olist multi-seller brief. "
        "Data: Olist public dataset (delivered, reviewed orders, Jan 2017–Aug 2018)."
    )
    st.caption(f"Script reruns in this session: {st.session_state.reruns}")
    st.caption(f"Data loading (cached): {load_seconds:.3f} s")

# --- Apply filters ---
selection = logic.filter_orders(
    orders,
    months=months,
    states=states,
    price_tiers=price_tiers,
    delivery_mode=delivery_mode,
)

# --- Header ---
st.title("Multiple sellers, multiple problems")
st.caption(
    "Even when delivered on time, orders with multiple items—especially those split across "
    "multiple sellers—see their 1-star review rate surge from ~5% to over 35%."
)

# --- Guardrail: minimum sample size (Part 6) ---
if len(selection) == 0:
    st.warning(
        "No orders match the current filter combination. "
        "Widen the purchase period, delivery timing, or state/price filters — or click **Reset filters**."
    )
    st.stop()

if len(selection) < logic.MIN_ORDERS:
    st.warning(
        f"Only **{len(selection):,} orders** match this selection, below the reliability threshold of "
        f"**{logic.MIN_ORDERS} orders** (needed to keep the 95% margin of error around ±0.26 stars on a 1–5 scale). "
        "Widen your filters or click **Reset filters** to display the charts."
    )
    st.stop()

kpis = logic.compute_kpis(selection)
basket_table = logic.score_by_basket(selection, min_band_orders=logic.MIN_BAND_ORDERS)

COLOR_SINGLE = "#9CA3AF"       # Neutral grey for baseline (1 item)
COLOR_MULTI_SAME = "#D97706"   # Amber for multi-item from the same seller
COLOR_MULTI_SELLER = "#DC2626" # Crimson for multi-seller fragmentation


def plot_key_finding(df_bands: pd.DataFrame, title: str) -> plt.Figure:
    """Bar chart of 1-star review rate by basket band (baseline in grey, problem bands in color)."""
    fig, ax = plt.subplots(figsize=(9.5, 4.4))

    y_pos = np.arange(len(df_bands))
    rates_pct = (df_bands["one_star_rate"].fillna(0.0) * 100.0).to_numpy()

    band_colors = {
        "1 item": COLOR_SINGLE,
        "2 items (1 seller)": "#F59E0B",
        "3+ items (1 seller)": COLOR_MULTI_SAME,
        "2 sellers": COLOR_MULTI_SELLER,
        "3+ sellers": "#991B1B",
    }

    max_val = float(np.nanmax(rates_pct)) if len(rates_pct) else 0.0
    x_limit = max(45.0, min(100.0, max_val * 1.28 + 5.0))

    for i, row in df_bands.iterrows():
        band = str(row["basket_band"])
        n = int(row["n_orders"])
        val = float(rates_pct[i])
        color = band_colors.get(band, COLOR_SINGLE)
        is_low = bool(row["low_sample"])

        if n == 0:
            ax.text(
                0.8,
                i,
                "No orders (n = 0)",
                va="center",
                ha="left",
                fontsize=9.5,
                color="#6B7280",
                style="italic",
            )
            continue

        ax.barh(
            i,
            val,
            color=color,
            alpha=0.45 if is_low else 0.92,
            hatch="///" if is_low else None,
            edgecolor=color if is_low else "none",
            height=0.58,
        )

        mean_txt = f"★ {row['mean_rating']:.2f}" if pd.notna(row["mean_rating"]) else "—"
        low_tag = "  ⚠ low n" if is_low else ""
        ax.text(
            val + x_limit * 0.015,
            i,
            f"{val:.1f}%  ({mean_txt}, n = {n:,}){low_tag}",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold" if row["group"] == "Multi-seller" and not is_low else "normal",
            color="#374151",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_bands["basket_band"].astype(str), fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, x_limit)
    ax.set_xlabel("Share of 1-star reviews (%)", fontsize=10, color="#374151")
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=12, color="#111827")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D1D5DB")
    ax.spines["bottom"].set_color("#D1D5DB")
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#9CA3AF")
    ax.set_axisbelow(True)

    fig.tight_layout()
    return fig


def plot_explore_grouped(df_exp: pd.DataFrame, dim_col: str, xlabel: str, title: str) -> plt.Figure:
    """Grouped bar chart of 1-star rate by basket_type across price tiers or top states."""
    categories = df_exp[dim_col].cat.categories.tolist() if hasattr(df_exp[dim_col], "cat") else df_exp[dim_col].unique().tolist()
    pivot_rate = df_exp.pivot(index=dim_col, columns="basket_type", values="one_star_rate").reindex(categories)
    pivot_n = df_exp.pivot(index=dim_col, columns="basket_type", values="n_orders").reindex(categories).fillna(0)

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    x = np.arange(len(categories))
    width = 0.25

    series_spec = [
        ("1 item", -width, COLOR_SINGLE),
        ("Multi-item (1 seller)", 0.0, COLOR_MULTI_SAME),
        ("Multi-seller", width, COLOR_MULTI_SELLER),
    ]

    max_y = 0.0
    for label, offset, color in series_spec:
        if label not in pivot_rate.columns:
            continue
        vals = (pivot_rate[label].fillna(0.0) * 100.0).to_numpy()
        counts = pivot_n[label].to_numpy()
        max_y = max(max_y, float(np.nanmax(vals)) if len(vals) else 0.0)

        for idx, (val, cnt) in enumerate(zip(vals, counts)):
            if cnt == 0:
                continue
            is_low = cnt < logic.MIN_BAND_ORDERS
            ax.bar(
                x[idx] + offset,
                val,
                width=width * 0.92,
                color=color,
                alpha=0.45 if is_low else 0.9,
                hatch="///" if is_low else None,
                edgecolor=color if is_low else "none",
                label=label if idx == 0 else None,
            )

    # Ensure legend always shows the 3 groups cleanly even if idx==0 had cnt==0.
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLOR_SINGLE, label="1 item (baseline)"),
        plt.Rectangle((0, 0), 1, 1, color=COLOR_MULTI_SAME, label="Multi-item (1 seller)"),
        plt.Rectangle((0, 0), 1, 1, color=COLOR_MULTI_SELLER, label="Multi-seller"),
    ]
    ax.legend(handles=handles, frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.03))

    ax.set_xticks(x)
    ax.set_xticklabels([str(c) for c in categories], fontsize=10)
    ax.set_ylim(0, max(45.0, min(100.0, max_y * 1.25 + 5.0)))
    ax.set_xlabel(xlabel, fontsize=10, color="#374151")
    ax.set_ylabel("Share of 1-star reviews (%)", fontsize=10, color="#374151")
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=24, color="#111827")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#9CA3AF")
    ax.set_axisbelow(True)

    fig.tight_layout()
    return fig


def plot_explore_monthly(df_exp: pd.DataFrame, title: str) -> plt.Figure:
    """Line chart of monthly 1-star rate by basket_type (masking months with low sample)."""
    months_order = sorted(df_exp["purchase_month"].unique().tolist())
    pivot_rate = df_exp.pivot(index="purchase_month", columns="basket_type", values="one_star_rate").reindex(months_order)
    pivot_n = df_exp.pivot(index="purchase_month", columns="basket_type", values="n_orders").reindex(months_order).fillna(0)

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    x = np.arange(len(months_order))

    series_spec = [
        ("1 item", COLOR_SINGLE, 1.8),
        ("Multi-item (1 seller)", COLOR_MULTI_SAME, 2.2),
        ("Multi-seller", COLOR_MULTI_SELLER, 2.4),
    ]

    for label, color, lw in series_spec:
        if label not in pivot_rate.columns:
            continue
        vals = (pivot_rate[label] * 100.0).where(pivot_n[label] >= logic.MIN_BAND_ORDERS)
        ax.plot(x, vals, marker="o", markersize=4.5, linewidth=lw, color=color, label=label)

    step = max(1, len(months_order) // 8)
    ax.set_xticks(x[::step])
    ax.set_xticklabels(months_order[::step], rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Share of 1-star reviews (%)", fontsize=10, color="#374151")
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=12, color="#111827")
    ax.legend(frameon=False, ncol=3, loc="upper left")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#9CA3AF")
    ax.set_axisbelow(True)

    fig.tight_layout()
    return fig


# --- Main layout: 3 tabs (Part 6) ---
tab_finding, tab_explore, tab_data = st.tabs(["The finding", "Explore", "Data"])

with tab_finding:
    # KPI row: 4 metrics, deltas only where comparing problem groups against the 1-item baseline.
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            label="Orders in selection",
            value=f"{kpis['n_orders']:,}",
        )

    with c2:
        val_single = f"{kpis['one_star_single']:.1%}" if kpis["one_star_single"] is not None else "N/A"
        st.metric(
            label="1-item · 1★ rate (baseline)",
            value=val_single,
        )

    with c3:
        if kpis["one_star_multi_same"] is not None:
            delta_same = (
                f"{(kpis['one_star_multi_same'] - kpis['one_star_single']) * 100:+.1f} pp vs 1 item"
                if kpis["one_star_single"] is not None
                else None
            )
            st.metric(
                label="Multi-item (1 seller) · 1★ rate",
                value=f"{kpis['one_star_multi_same']:.1%}",
                delta=delta_same,
                delta_color="inverse",
            )
        else:
            st.metric(label="Multi-item (1 seller) · 1★ rate", value="N/A")

    with c4:
        if kpis["one_star_multi_seller"] is not None:
            delta_multi = (
                f"{(kpis['one_star_multi_seller'] - kpis['one_star_single']) * 100:+.1f} pp vs 1 item"
                if kpis["one_star_single"] is not None
                else None
            )
            label_multi = (
                f"Multi-seller · 1★ rate (n={kpis['n_multi_seller']})"
                if kpis["n_multi_seller"] < logic.MIN_BAND_ORDERS
                else "Multi-seller · 1★ rate"
            )
            st.metric(
                label=label_multi,
                value=f"{kpis['one_star_multi_seller']:.1%}",
                delta=delta_multi,
                delta_color="inverse",
            )
        else:
            st.metric(label="Multi-seller · 1★ rate", value="N/A")

    finding_title = logic.build_finding_title(kpis, delivery_mode)
    fig_main = plot_key_finding(basket_table, finding_title)
    st.pyplot(fig_main, width="stretch")
    plt.close(fig_main)

    low_bands = basket_table[(basket_table["n_orders"] > 0) & (basket_table["low_sample"])]
    scope_bits = [
        delivery_mode.lower(),
        f"{months[0]} to {months[1]}",
        f"states: {', '.join(states)}" if states else "all states",
        f"price: {', '.join(price_tiers)}" if price_tiers else "all price tiers",
    ]
    st.caption(
        f"Based on **{kpis['n_orders']:,} orders** ({' · '.join(scope_bits)}). "
        f"Grey = baseline (1 item); amber = multi-item same seller; red = multi-seller fragmentation. "
        f"Bands with fewer than {logic.MIN_BAND_ORDERS} orders are hatched."
    )

    if not low_bands.empty:
        flagged = ", ".join(
            f"{r['basket_band']} (n={int(r['n_orders'])})" for _, r in low_bands.iterrows()
        )
        st.info(
            f"Low-sample caution: {flagged} have fewer than {logic.MIN_BAND_ORDERS} orders in this slice "
            f"(95% rating margin of error > ±0.47 stars). Interpret those bars with caution."
        )

    with st.expander("Executive brief: What we know, what we don't know, what we recommend", expanded=False):
        st.markdown("#### What we know")
        st.write(
            "Out of 89,182 orders delivered on time between January 2017 and August 2018, "
            "a standard single-item order earns an average rating of 4.36, with only 5.2% 1-star reviews. "
            "When a customer orders multiple items from the same seller, the 1-star rate more than triples "
            "(to 16.6%, mean 3.85 — often linked to incomplete packages or missing items). "
            "When an order is split across several sellers, the average rating drops to 2.87 and 35.3% of "
            "customers leave a 1-star review — rising to 52.5% for 3+ sellers. "
            "This pattern persists across all major Brazilian states and across all order price tiers."
        )

        st.markdown("#### What we don't know")
        st.write(
            "The Olist dataset records only a single delivery timestamp per order (`order_delivered_customer_date`), "
            "a single overall review, and does not include package weight. "
            "Consequently, we cannot measure the exact gap in days between the first and last parcel in a split "
            "delivery, nor distinguish a misunderstood split shipment from a genuine fulfillment omission."
        )

        st.markdown("#### What we recommend")
        st.markdown(
            "- **Immediate UX intervention (low cost / high impact):** State clearly at checkout and in "
            "confirmation emails that *\"Your order is shipped by X sellers in X separate packages,\"* with "
            "a distinct tracking link per seller.\n"
            "- **Overhaul the feedback trigger:** Send the satisfaction survey only once the final sub-parcel "
            "is confirmed delivered, and allow per-seller ratings.\n"
            "- **Merchant fulfillment checks:** Add mandatory item-scanning or weight verification on "
            "multi-item single-seller orders to curb missing-item errors."
        )

with tab_explore:
    explore_view = st.radio(
        "Check whether the multi-seller penalty persists across:",
        options=["Order price tier", "Top customer states", "Purchase month"],
        horizontal=True,
    )

    if explore_view == "Order price tier":
        exp_df = logic.explore_by_dimension(selection, "price_tier")
        fig_exp = plot_explore_grouped(
            exp_df,
            dim_col="price_tier",
            xlabel="Order items value",
            title="Does the multi-seller penalty hold across all price tiers?",
        )
        st.pyplot(fig_exp, width="stretch")
        plt.close(fig_exp)
        st.caption(
            f"Based on **{kpis['n_orders']:,} orders** ({delivery_mode.lower()}, {months[0]} to {months[1]}). "
            f"Hatched bars indicate fewer than {logic.MIN_BAND_ORDERS} orders in that cell."
        )
    elif explore_view == "Top customer states":
        exp_df = logic.explore_by_dimension(selection, "customer_state", top_n_states=8)
        fig_exp = plot_explore_grouped(
            exp_df,
            dim_col="customer_state",
            xlabel="Customer state (top 8 by volume in selection)",
            title="Does the multi-seller penalty hold across major Brazilian states?",
        )
        st.pyplot(fig_exp, width="stretch")
        plt.close(fig_exp)
        st.caption(
            f"Showing the top states within the **{kpis['n_orders']:,} selected orders** "
            f"({delivery_mode.lower()}, {months[0]} to {months[1]}). "
            f"Hatched bars indicate fewer than {logic.MIN_BAND_ORDERS} orders in that cell."
        )
    else:
        exp_df = logic.explore_by_dimension(selection, "purchase_month")
        fig_exp = plot_explore_monthly(
            exp_df,
            title="Monthly 1-star review rate by basket composition",
        )
        st.pyplot(fig_exp, width="stretch")
        plt.close(fig_exp)
        st.caption(
            f"Based on **{kpis['n_orders']:,} orders** ({delivery_mode.lower()}, {months[0]} to {months[1]}). "
            f"Months with fewer than {logic.MIN_BAND_ORDERS} orders in a series are omitted to avoid noisy spikes."
        )

with tab_data:
    st.subheader("Underlying table behind the key figure")
    st.write(
        "Each row corresponds to one ordered basket band shown in **The finding**, "
        "with its order count, share of the selection, mean rating, 1-star review rate, "
        "and approximate 95% margin of error on the mean rating ($2\\sigma / \\sqrt{n}$)."
    )

    display_df = basket_table.copy()
    display_df["share_of_orders"] = display_df["share_of_orders"] * 100.0
    display_df["one_star_rate"] = display_df["one_star_rate"] * 100.0
    display_df = display_df.rename(
        columns={
            "basket_band": "Basket band",
            "group": "Group",
            "n_orders": "Orders (n)",
            "share_of_orders": "Share (%)",
            "mean_rating": "Mean rating (1–5)",
            "one_star_rate": "1-star rate (%)",
            "margin_of_error": "±95% margin (stars)",
            "low_sample": f"Low sample (n < {logic.MIN_BAND_ORDERS})",
        }
    )

    st.dataframe(
        display_df,
        hide_index=True,
        width="stretch",
        column_config={
            "Orders (n)": st.column_config.NumberColumn(format="%d"),
            "Share (%)": st.column_config.NumberColumn(format="%.1f%%"),
            "Mean rating (1–5)": st.column_config.NumberColumn(format="%.2f"),
            "1-star rate (%)": st.column_config.NumberColumn(format="%.1f%%"),
            "±95% margin (stars)": st.column_config.NumberColumn(format="±%.2f"),
        },
    )

    std_txt = f"{kpis['review_score_std']:.2f}" if kpis["review_score_std"] is not None else "N/A"
    me_txt = f"±{kpis['margin_of_error']:.2f}" if kpis["margin_of_error"] is not None else "N/A"
    st.caption(
        f"Selection summary: **{kpis['n_orders']:,} orders**, review score std = {std_txt}, "
        f"overall 95% mean rating margin of error = {me_txt} stars."
    )
