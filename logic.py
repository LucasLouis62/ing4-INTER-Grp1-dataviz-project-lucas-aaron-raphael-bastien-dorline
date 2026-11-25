"""Analysis logic of the app: pure functions, no Streamlit inside.

Activity 3: write the body of each function. Reuse what you did in part 4 of the course,
and check every result yourself before moving on (see the learning page).
"""
from pathlib import Path

import pandas as pd

DATA_FILE = Path(__file__).parent / "data" / "olist_commandes.csv.gz"

# Comparable period: the months with a full flow of orders (part 4, "Get to know the data").
FIRST_MONTH, LAST_MONTH = "2017-01", "2018-08"

SELLER_SIZES = ["Small", "Medium", "Large"]


def load_orders(path: Path = DATA_FILE) -> pd.DataFrame:
    orders = pd.read_csv(path, parse_dates=["order_purchase_timestamp", "order_estimated_delivery_date", "order_delivered_customer_date"])

    delivered = orders[orders["order_status"] == "delivered"]
    
    with_date = delivered[delivered["order_delivered_customer_date"].notna()]
    
    reviewed = with_date[with_date["review_score"].notna()].copy()
    
    reviewed["purchase_month"] = reviewed["order_purchase_timestamp"].dt.to_period("M").dt.strftime("%Y-%m")
    
    population = reviewed[(reviewed["purchase_month"] >= FIRST_MONTH) & (reviewed["purchase_month"] <= LAST_MONTH)].copy()
    
    population["delay_days"] = (population["order_delivered_customer_date"].dt.normalize() - population["order_estimated_delivery_date"].dt.normalize()).dt.days
    
    population["late"] = population["delay_days"] > 0
    
    seller_counts = population["seller_id"].value_counts()
    
    def assign_size(count):
        if count < 50:
            return "Small"
        elif count < 200:
            return "Medium"
        else:
            return "Large"
            
    seller_sizes = seller_counts.apply(assign_size)
    population["seller_size"] = population["seller_id"].map(seller_sizes)

    return population


def filter_orders(orders: pd.DataFrame, months: tuple[str, str],
                  states: list[str], seller_sizes: list[str]) -> pd.DataFrame:
    """Keep the orders purchased between months[0] and months[1] (both included).
    An empty list of states or seller sizes means "no filter on this column"."""
    
    # 1. Filter by purchase month (inclusive)[cite: 7]
    filtered = orders[
        (orders["purchase_month"] >= months[0]) & 
        (orders["purchase_month"] <= months[1])
    ].copy()
    
    # 2. Filter by customer state if the list is not empty[cite: 7]
    if states:
        filtered = filtered[filtered["customer_state"].isin(states)]
        
    # 3. Filter by seller size if the list is not empty[cite: 7]
    if seller_sizes:
        filtered = filtered[filtered["seller_size"].isin(seller_sizes)]
        
    return filtered


def compute_kpis(orders: pd.DataFrame) -> dict:
    """Return the indicators of the brief for the given orders, as a dictionary:
    n_orders, late_rate, score_on_time, score_late, one_star_late (share of 1-star ratings among late orders).
    The function must not fail when there is no late order in the selection."""
    
    n_orders = len(orders)
    
    # Return safely if there are no orders at all[cite: 7]
    if n_orders == 0:
        return {
            "n_orders": 0,
            "late_rate": None,
            "score_on_time": None,
            "score_late": None,
            "one_star_late": None
        }
        
    late_orders = orders[orders["late"] == True]
    on_time_orders = orders[orders["late"] == False]
    
    late_rate = len(late_orders) / n_orders
    score_on_time = on_time_orders["review_score"].mean() if not on_time_orders.empty else None
    score_late = late_orders["review_score"].mean() if not late_orders.empty else None
    
    # Share of 1-star ratings among late orders[cite: 7]
    if not late_orders.empty:
        one_star_late = (late_orders["review_score"] == 1).mean()
    else:
        one_star_late = None # Gracefully handle cases with no late orders[cite: 7]
        
    return {
        "n_orders": n_orders,
        "late_rate": late_rate,
        "score_on_time": score_on_time,
        "score_late": score_late,
        "one_star_late": one_star_late
    }


def score_by_delay(orders: pd.DataFrame) -> pd.DataFrame:
    """Return the table behind the key figure of the brief: one row per delay band,
    in chronological order, with the mean rating and the number of orders of each band."""
    
    # 1. Define bands matching the brief's analysis[cite: 7]
    edges = [-float("inf"), -15, -8, -1, 0, 3, 7, 14, float("inf")]
    labels = ["≤ −15", "−14 to −8", "−7 to −1", "on the day", "+1 to +3", "+4 to +7", "+8 to +14", "≥ +15"]
    
    # 2. Categorize delays into the chronological bands[cite: 7]
    orders = orders.copy()
    orders["delay_band"] = pd.cut(orders["delay_days"], bins=edges, labels=labels)
    
    # 3. Aggregate to find mean rating and order count per band[cite: 7]
    grouped = orders.groupby("delay_band", observed=True)["review_score"].agg(
        mean_rating="mean", 
        number_of_orders="size"
    ).reset_index()
    
    # 4. Fill NA for bands with zero orders
    grouped["number_of_orders"] = grouped["number_of_orders"].fillna(0)
    
    return grouped
