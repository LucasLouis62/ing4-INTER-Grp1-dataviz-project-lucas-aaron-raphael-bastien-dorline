# Design decisions

Write two or three lines per section, in your own words. This file is part of your submission.

## 1. The message of my brief
Even when delivered within the promised timeframe, orders containing multiple items—especially those split across several sellers—cause the rate of 1-star reviews to jump from 5.2% (single-item orders) to 16.6% (multi-item, same seller) and 35.3% (multi-seller orders).

## 2. Three questions my reader would ask (activity 1)
1. Do baskets containing multiple items receive significantly lower ratings than orders consisting of a single item?
2. Does dissatisfaction with multi-item shopping carts stem from the number of items (from the same seller) or from the fragmentation across multiple sellers?
3. Does this effect persist when late orders are excluded and the order price is controlled for? *(Note: package weight is not present in `olist_commandes.csv.gz`, so order items value is used as the price control.)*

## 3. What I cache, and why (activity 4)
I wrap `logic.load_orders()` inside `get_orders()` decorated with `@st.cache_data` in `app.py` and call it once per script run. This ensures that reading the compressed CSV, parsing dates, filtering the comparable period, and computing derived basket and price-tier columns happen only once, keeping reruns near-instant when the user interacts with sidebar filters.

## 4. My filters and their default values (activity 5)
All four sidebar filters map directly to the brief's questions and are reset via a **Reset filters** button driven by `st.session_state.filters_version` (embedded in every widget key):
- **Delivery timing (radio):** Defaults to `On-time only` to reflect the brief's core claim ("even when delivered on time") and isolate basket composition from delivery delays; users can switch to `All delivered orders` or `Late only` to verify Q3.
- **Purchase period (select_slider):** Defaults to the full comparable period (`2017-01` to `2018-08`, 89,182 on-time orders / 95,560 total) to maximize statistical power by default.
- **Customer states (multiselect):** Defaults to empty (all 27 states included) to avoid geographic bias, while letting readers verify persistence across major Brazilian states.
- **Order price tier (multiselect):** Defaults to empty (all price tiers included). Thresholds (`Low < R$50`, `Medium R$50–150`, `High > R$150`) follow the empirical quartiles of `items_value` (Q1 ≈ R$46, Q3 ≈ R$150) to answer Q3 without package weight.

## 5. My indicators, my minimum sample size, my layout (activity 6)
- **Indicators (4 KPIs):** `Orders in selection`, `1-item · 1★ rate (baseline)` (no delta), `Multi-item (1 seller) · 1★ rate`, and `Multi-seller · 1★ rate`. Percentage-point deltas (`delta_color="inverse"`) are shown only on the two multi-item/multi-seller KPIs relative to the 1-item baseline, directly answering Q1 and Q2.
- **Minimum sample size (`MIN_ORDERS = 100` & `MIN_BAND_ORDERS = 30`):** On the Olist population, the standard deviation of `review_score` is $\sigma = 1.284$ overall ($\sigma = 1.148$ on-time). Using the 95% margin of error $\text{ME} \approx 2\sigma / \sqrt{n} \approx 2.57 / \sqrt{n}$, setting `MIN_ORDERS = 100` bounds global mean-rating uncertainty to $\pm 0.26$ stars; below 100 orders the app halts with `st.warning` and `st.stop()`. Because `3+ sellers` and narrow slices can still contain sparse bands, individual bands with $n < 30$ ($\text{ME} > \pm 0.47$ stars) are visually hatched, annotated with `⚠ low n`, and accompanied by a caution banner.
- **Layout and dynamic chart title:** The page uses three tabs — **The finding** (KPI row, key horizontal bar chart from `score_by_basket` with baseline in grey and problem bands in amber/crimson, order-count caption, and collapsible executive brief), **Explore** (robustness checks by price tier, top customer states, and purchase month), and **Data** (full band table with counts, shares, mean ratings, 1-star rates, and ±95% margins). The key chart title is generated dynamically by `logic.build_finding_title()` so it always matches the active delivery mode, observed rates, and low-sample conditions rather than hardcoding a single headline.

## 6. Three differences with the reference app, and which choice is better (activity 7)
