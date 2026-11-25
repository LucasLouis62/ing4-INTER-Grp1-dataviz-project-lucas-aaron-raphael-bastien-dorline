import streamlit as st
import logic
import time

@st.cache_data
def get_orders():
    """The population of the brief, loaded once and reused by every rerun."""
    return logic.load_orders()

start = time.perf_counter()
orders = logic.load_orders()
load_seconds = time.perf_counter() - start

st.session_state.reruns = st.session_state.get("reruns", 0) + 1

with st.sidebar:
    st.caption(f"Script reruns in this session: {st.session_state.reruns}")
    st.caption(f"Data loading: {load_seconds:.2f} s")

orders = get_orders()

st.set_page_config(page_title="Olist · Self Investigation", layout="wide")

orders = logic.load_orders()

st.title("Multiple seller, multiple problems")
st.caption("Even when delivered within the promised timeframe, orders containing multiple items—especially those split across several sellers—cause the rate of 1-star reviews to jump from 7% to over 33%.")

with st.sidebar:
    st.subheader("About")
    st.write("Interactive version of the Olist delivery brief. Data: Olist public dataset.")

# Affichage du contenu du brief exécutif
st.markdown("### What we know")
st.write(
    "Out of approximately 87,000 orders delivered on time between February 2017 and August 2018, "
    "a standard order (consisting of one item) received an average rating of 4.29, with only 7% of reviews being 1-star. "
    "When a customer orders multiple items from the same seller, the rate of 1-star reviews doubles (to ~18%, typically due to incomplete packages or missing items). "
    "When an order involves several different sellers, the average rating drops to 3.11, and more than a third of customers provide a 1-star rating. "
    "This pattern persists across all major Brazilian states and throughout all price ranges."
)

st.markdown("### What we don't know")
st.write(
    "The Olist database records only a single delivery date per order (`order_delivered_customer_date`) and a single overall feedback form. "
    "Consequently, we cannot measure the exact time gap—in days—between the receipt of the first and second packages in multi-seller purchases, "
    "nor can we automatically distinguish between a split delivery that was simply misunderstood by the customer and an instance where the merchant genuinely failed to include an item."
)

st.markdown("### What we recommend")
st.markdown(
    """
    - **Immediate UX intervention (low cost / high impact):** Clearly state during checkout and in follow-up emails that "Your order is being shipped by X different sellers and will arrive in X separate packages," providing a distinct tracking number for each seller.
    - **Overhaul of the feedback trigger mechanism:** The satisfaction survey should only be sent once the delivery of the final sub-parcel of an order has been confirmed, and customers should be able to rate each seller individually.
    - **Merchant logistics control:** Implement a mandatory weight-verification or individual-item scanning step for multi-item orders from the same seller, in order to reduce fulfillment errors (such as missing items).
    """
)

st.write(f"{len(orders):,} orders loaded.")