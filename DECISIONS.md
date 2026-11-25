# Design decisions

Write two or three lines per section, in your own words. This file is part of your submission.

## 1. The message of my brief
Even when delivered within the promised timeframe, orders containing multiple items—especially those split across several sellers—cause the rate of 1-star reviews to jump from 7% to over 33%.

## 2. Three questions my reader would ask (activity 1)
1. Do baskets containing multiple items receive significantly lower ratings than orders consisting of a single item?
2. Does dissatisfaction with multi-item shopping carts stem from the number of items (from the same seller) or from the fragmentation across multiple sellers?
3. Does this effect persist when late orders are excluded and the price or weight of the package is controlled for?

## 3. What I cache, and why (activity 4)
I cache the `load_orders()` function using `@st.cache_data`. This ensures that the heavy operations of reading the CSV, converting date columns, and computing the population logic are only executed once, significantly speeding up the app's reload time when the user interacts with the UI filters.

## 4. My filters and their default values (activity 5)
- **Months slider:** Default is the full comparable period (`2017-01` to `2018-08`) to maximize the data volume analyzed by default.
- **States multiselect:** Default is empty (meaning all states are included) to avoid early bias, though users can drill down geographically.
- **Seller Sizes:** Default is empty (all sizes included). The thresholds were chosen as follows: "Small" (<50 orders), "Medium" (50 to 199 orders), and "Large" (>=200 orders), based on the part 4 observation that large sellers handle the bulk of reliable logistics.

## 5. My indicators, my minimum sample size, my layout (activity 6)

## 6. Three differences with the reference app, and which choice is better (activity 7)
