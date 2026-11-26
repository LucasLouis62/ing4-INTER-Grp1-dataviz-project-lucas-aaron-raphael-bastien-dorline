"""Analysis logic of the Olist multi-item / multi-seller app: pure functions, no Streamlit inside."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_FILE = Path(__file__).parent / "data" / "olist_commandes.csv.gz"

# Comparable period: months with a full flow of delivered orders.
FIRST_MONTH, LAST_MONTH = "2017-01", "2018-08"

DELIVERY_MODES = ["On-time only", "All delivered orders", "Late only"]

BASKET_TYPES = [
    "1 item",
    "Multi-item (1 seller)",
    "Multi-seller",
]

BASKET_BANDS = [
    "1 item",
    "2 items (1 seller)",
    "3+ items (1 seller)",
    "2 sellers",
    "3+ sellers",
]

BAND_TO_GROUP = {
    "1 item": "1 item",
    "2 items (1 seller)": "Multi-item (1 seller)",
    "3+ items (1 seller)": "Multi-item (1 seller)",
    "2 sellers": "Multi-seller",
    "3+ sellers": "Multi-seller",
}

PRICE_TIERS = [
    "Low (< R$50)",
    "Medium (R$50–150)",
    "High (> R$150)",
]

# Guardrail thresholds derived from review_score standard deviation (sigma ≈ 1.28 overall, 1.15 on-time):
# - MIN_ORDERS = 100 keeps the 95% margin of error (2 * sigma / sqrt(n)) around ±0.26 stars globally.
# - MIN_BAND_ORDERS = 30 flags individual basket bands with wide uncertainty (> ±0.47 stars).
MIN_ORDERS = 100
MIN_BAND_ORDERS = 30


def load_orders(path: Path = DATA_FILE) -> pd.DataFrame:
    """Load and prepare the delivered, reviewed Olist orders over the comparable period."""
    orders = pd.read_csv(
        path,
        parse_dates=[
            "order_purchase_timestamp",
            "order_estimated_delivery_date",
            "order_delivered_customer_date",
        ],
    )

    population = orders[
        (orders["order_status"] == "delivered")
        & orders["order_delivered_customer_date"].notna()
        & orders["review_score"].notna()
    ].copy()

    population["purchase_month"] = (
        population["order_purchase_timestamp"].dt.to_period("M").dt.strftime("%Y-%m")
    )
    population = population[
        (population["purchase_month"] >= FIRST_MONTH)
        & (population["purchase_month"] <= LAST_MONTH)
    ].copy()

    population["delay_days"] = (
        population["order_delivered_customer_date"].dt.normalize()
        - population["order_estimated_delivery_date"].dt.normalize()
    ).dt.days
    population["late"] = population["delay_days"] > 0

    # Basket type (3 macro groups) and granular basket bands (5 ordered levels).
    basket_type_values = np.select(
        [
            population["n_items"] == 1,
            (population["n_items"] > 1) & (population["n_sellers"] == 1),
            population["n_sellers"] > 1,
        ],
        BASKET_TYPES,
        default="1 item",
    )
    population["basket_type"] = pd.Categorical(
        basket_type_values, categories=BASKET_TYPES, ordered=True
    )

    basket_band_values = np.select(
        [
            population["n_items"] == 1,
            (population["n_items"] == 2) & (population["n_sellers"] == 1),
            (population["n_items"] >= 3) & (population["n_sellers"] == 1),
            population["n_sellers"] == 2,
            population["n_sellers"] >= 3,
        ],
        BASKET_BANDS,
        default="1 item",
    )
    population["basket_band"] = pd.Categorical(
        basket_band_values, categories=BASKET_BANDS, ordered=True
    )

    # Order value tiers (items_value) to control for basket price (package weight is absent from the CSV).
    population["price_tier"] = pd.cut(
        population["items_value"],
        bins=[-float("inf"), 50.0, 150.0, float("inf")],
        labels=PRICE_TIERS,
        ordered=True,
    )

    return population


def filter_orders(
    orders: pd.DataFrame,
    months: tuple[str, str],
    states: list[str],
    price_tiers: list[str],
    delivery_mode: str = "On-time only",
) -> pd.DataFrame:
    """Filter orders without mutating the input DataFrame.

    - months: inclusive (start_month, end_month) strings ("YYYY-MM").
    - states: empty list means all customer states.
    - price_tiers: empty list means all order price tiers.
    - delivery_mode: "On-time only", "All delivered orders", or "Late only".
    """
    if orders.empty:
        return orders.copy()

    mask = (orders["purchase_month"] >= months[0]) & (orders["purchase_month"] <= months[1])

    if delivery_mode == "On-time only":
        mask &= ~orders["late"]
    elif delivery_mode == "Late only":
        mask &= orders["late"]
    elif delivery_mode != "All delivered orders":
        raise ValueError(f"Unknown delivery_mode: {delivery_mode!r}")

    if states:
        mask &= orders["customer_state"].isin(states)

    if price_tiers:
        mask &= orders["price_tier"].isin(price_tiers)

    return orders.loc[mask].copy()


def _group_metrics(subset: pd.DataFrame) -> tuple[int, float | None, float | None]:
    """Return (count, mean_rating, one_star_rate) safely for a possibly empty subset."""
    count = int(len(subset))
    if count == 0:
        return 0, None, None
    mean_rating = float(subset["review_score"].mean())
    one_star_rate = float((subset["review_score"] == 1).mean())
    return count, mean_rating, one_star_rate


def compute_kpis(orders: pd.DataFrame) -> dict:
    """Return the key indicators of the multi-item / multi-seller brief.

    Handles empty selections and missing groups (e.g. 0 multi-seller or 0 late orders)
    by returning None for undefined rates or means.
    """
    n_orders = int(len(orders))
    if n_orders == 0:
        return {
            "n_orders": 0,
            "late_rate": None,
            "multi_item_rate": None,
            "multi_seller_rate": None,
            "n_single": 0,
            "n_multi_same": 0,
            "n_multi_seller": 0,
            "score_single": None,
            "score_multi_same": None,
            "score_multi_seller": None,
            "one_star_single": None,
            "one_star_multi_same": None,
            "one_star_multi_seller": None,
            "review_score_std": None,
            "margin_of_error": None,
        }

    single = orders[orders["basket_type"] == "1 item"]
    multi_same = orders[orders["basket_type"] == "Multi-item (1 seller)"]
    multi_seller = orders[orders["basket_type"] == "Multi-seller"]

    n_single, score_single, one_star_single = _group_metrics(single)
    n_multi_same, score_multi_same, one_star_multi_same = _group_metrics(multi_same)
    n_multi_seller, score_multi_seller, one_star_multi_seller = _group_metrics(multi_seller)

    review_score_std = float(orders["review_score"].std()) if n_orders >= 2 else None
    margin_of_error = (
        float(2.0 * review_score_std / np.sqrt(n_orders))
        if review_score_std is not None
        else None
    )

    return {
        "n_orders": n_orders,
        "late_rate": float(orders["late"].mean()),
        "multi_item_rate": float((orders["n_items"] > 1).mean()),
        "multi_seller_rate": float((orders["n_sellers"] > 1).mean()),
        "n_single": n_single,
        "n_multi_same": n_multi_same,
        "n_multi_seller": n_multi_seller,
        "score_single": score_single,
        "score_multi_same": score_multi_same,
        "score_multi_seller": score_multi_seller,
        "one_star_single": one_star_single,
        "one_star_multi_same": one_star_multi_same,
        "one_star_multi_seller": one_star_multi_seller,
        "review_score_std": review_score_std,
        "margin_of_error": margin_of_error,
    }


def score_by_basket(
    orders: pd.DataFrame,
    min_band_orders: int = MIN_BAND_ORDERS,
) -> pd.DataFrame:
    """Return the table behind the key figure: one row per ordered basket band.

    Preserves all 5 bands even when some bands have 0 orders, and flags low-sample
    bands (n_orders < min_band_orders) alongside the 95% margin of error on ratings.
    """
    total = len(orders)

    if total == 0:
        return pd.DataFrame(
            {
                "basket_band": pd.Categorical(BASKET_BANDS, categories=BASKET_BANDS, ordered=True),
                "group": [BAND_TO_GROUP[b] for b in BASKET_BANDS],
                "n_orders": [0] * len(BASKET_BANDS),
                "share_of_orders": [0.0] * len(BASKET_BANDS),
                "mean_rating": [np.nan] * len(BASKET_BANDS),
                "one_star_rate": [np.nan] * len(BASKET_BANDS),
                "margin_of_error": [np.nan] * len(BASKET_BANDS),
                "low_sample": [True] * len(BASKET_BANDS),
            }
        )

    work = orders[["basket_band", "review_score"]].copy()
    work["is_one_star"] = (work["review_score"] == 1).astype(float)

    grouped = (
        work.groupby("basket_band", observed=False)
        .agg(
            n_orders=("review_score", "size"),
            mean_rating=("review_score", "mean"),
            rating_std=("review_score", "std"),
            one_star_rate=("is_one_star", "mean"),
        )
        .reset_index()
    )

    grouped["n_orders"] = grouped["n_orders"].fillna(0).astype(int)
    grouped["group"] = grouped["basket_band"].astype(str).map(BAND_TO_GROUP)
    grouped["share_of_orders"] = grouped["n_orders"] / total
    grouped["margin_of_error"] = np.where(
        grouped["n_orders"] >= 2,
        2.0 * grouped["rating_std"] / np.sqrt(grouped["n_orders"]),
        np.nan,
    )
    grouped["low_sample"] = grouped["n_orders"] < min_band_orders

    return grouped[
        [
            "basket_band",
            "group",
            "n_orders",
            "share_of_orders",
            "mean_rating",
            "one_star_rate",
            "margin_of_error",
            "low_sample",
        ]
    ]


def explore_by_dimension(
    orders: pd.DataFrame,
    dimension: str,
    top_n_states: int = 8,
    min_cell_orders: int = MIN_BAND_ORDERS,
) -> pd.DataFrame:
    """Aggregate 1-star rates and mean ratings by basket_type across an exploration dimension.

    Supported dimensions:
    - "price_tier": controls for order value (Low / Medium / High).
    - "customer_state": top N customer states by volume in the selection.
    - "purchase_month": monthly evolution of 1-star rate by basket_type.
    """
    if dimension not in {"price_tier", "customer_state", "purchase_month"}:
        raise ValueError(f"Unsupported exploration dimension: {dimension!r}")

    if orders.empty:
        return pd.DataFrame(
            columns=[dimension, "basket_type", "n_orders", "mean_rating", "one_star_rate", "low_sample"]
        )

    work = orders[[dimension, "basket_type", "review_score"]].copy()
    work["is_one_star"] = (work["review_score"] == 1).astype(float)

    if dimension == "customer_state":
        top_states = work["customer_state"].value_counts().head(top_n_states).index.tolist()
        work = work[work["customer_state"].isin(top_states)].copy()
        work["customer_state"] = pd.Categorical(
            work["customer_state"], categories=top_states, ordered=True
        )

    grouped = (
        work.groupby([dimension, "basket_type"], observed=False)
        .agg(
            n_orders=("review_score", "size"),
            mean_rating=("review_score", "mean"),
            one_star_rate=("is_one_star", "mean"),
        )
        .reset_index()
    )
    grouped["n_orders"] = grouped["n_orders"].fillna(0).astype(int)
    grouped["low_sample"] = grouped["n_orders"] < min_cell_orders
    return grouped


def build_finding_title(
    kpis: dict,
    delivery_mode: str,
    min_band_orders: int = MIN_BAND_ORDERS,
) -> str:
    """Generate a data-driven chart title coherent with the current selection."""
    prefix_map = {
        "On-time only": "Even on time",
        "All delivered orders": "Across delivered orders",
        "Late only": "Among late orders",
    }
    prefix = prefix_map.get(delivery_mode, "In this selection")

    r_single = kpis.get("one_star_single")
    r_same = kpis.get("one_star_multi_same")
    r_multi = kpis.get("one_star_multi_seller")
    n_single = kpis.get("n_single", 0)
    n_same = kpis.get("n_multi_same", 0)
    n_multi = kpis.get("n_multi_seller", 0)

    if (
        r_single is not None
        and r_multi is not None
        and n_single >= min_band_orders
        and n_multi >= min_band_orders
    ):
        diff_pp = (r_multi - r_single) * 100
        if diff_pp >= 5.0:
            return (
                f"{prefix}, 1-star reviews jump from {r_single:.1%} (1 item) "
                f"to {r_multi:.1%} (multi-seller)"
            )
        if diff_pp <= -5.0:
            return (
                f"{prefix}, multi-seller orders record fewer 1-star reviews "
                f"({r_multi:.1%}) than 1-item orders ({r_single:.1%})"
            )
        return (
            f"{prefix}, 1-star rates remain close between 1-item ({r_single:.1%}) "
            f"and multi-seller orders ({r_multi:.1%})"
        )

    if (
        r_single is not None
        and r_same is not None
        and n_single >= min_band_orders
        and n_same >= min_band_orders
    ):
        return (
            f"{prefix}, multi-item (1 seller) orders reach {r_same:.1%} 1-star reviews "
            f"vs {r_single:.1%} for 1 item (multi-seller n={n_multi} too small)"
        )

    return f"{prefix}, 1-star review rate by basket composition (n = {kpis.get('n_orders', 0):,})"
