"""
Generate synthetic Dollar General-style marketing + transaction data.

Outputs (data/raw):
- customers.csv
- stores.csv
- products.csv
- transactions.csv
- campaigns.csv
- impressions.csv
- offers.csv
- redemptions.csv

Design goals:
- 4 categories (high-profit style)
- customer segments with different price sensitivity + response rates
- campaigns with varying discount mechanics + channels
- realistic-ish basket + visit patterns
"""

import os
from dataclasses import dataclass
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

np.random.seed(42)

RAW_DIR = os.path.join("data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)

CATEGORIES = [
    "Snacks & Candy",
    "Beverages",
    "Tobacco / Nicotine Alternatives",
    "Household Essentials",
]

CHANNELS = ["Email", "SMS", "App Push", "In-Store Coupon"]
MECHANICS = ["$ Off", "% Off", "BOGO", "Buy X Get Y"]
SEGMENTS = ["Value Seekers", "Convenience Loyalists", "Deal Hunters", "Habitual Buyers"]

@dataclass
class Params:
    n_customers: int = 25000
    n_stores: int = 250
    n_products: int = 800
    days: int = 140  # ~20 weeks
    n_campaigns: int = 36

P = Params()

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# --- stores ---
stores = pd.DataFrame({
    "store_id": np.arange(1, P.n_stores + 1),
    "region": np.random.choice(["Southeast", "Midwest", "Northeast", "South Central"], size=P.n_stores, p=[0.45, 0.25, 0.10, 0.20]),
    "store_tier": np.random.choice(["A", "B", "C"], size=P.n_stores, p=[0.30, 0.50, 0.20]),
    "rural_urban": np.random.choice(["Rural", "Suburban", "Urban"], size=P.n_stores, p=[0.55, 0.30, 0.15]),
})
stores.to_csv(os.path.join(RAW_DIR, "stores.csv"), index=False)

# --- customers ---
customers = pd.DataFrame({
    "customer_id": np.arange(1, P.n_customers + 1),
    "segment": np.random.choice(SEGMENTS, size=P.n_customers, p=[0.35, 0.25, 0.25, 0.15]),
    "home_store_id": np.random.choice(stores["store_id"].values, size=P.n_customers),
    "tenure_months": np.random.gamma(shape=3.0, scale=10.0, size=P.n_customers).astype(int).clip(0, 120),
})
# behavioral priors
seg_price_sens = {"Value Seekers": 1.2, "Deal Hunters": 1.35, "Convenience Loyalists": 0.8, "Habitual Buyers": 0.9}
seg_base_resp = {"Value Seekers": 0.07, "Deal Hunters": 0.09, "Convenience Loyalists": 0.05, "Habitual Buyers": 0.04}

customers["price_sensitivity"] = customers["segment"].map(seg_price_sens) + np.random.normal(0, 0.1, size=P.n_customers)
customers["base_response_rate"] = customers["segment"].map(seg_base_resp) + np.random.normal(0, 0.01, size=P.n_customers)
customers["household_size"] = np.random.choice([1,2,3,4,5], size=P.n_customers, p=[0.22,0.28,0.23,0.17,0.10])
customers["loyalty_score"] = sigmoid((customers["tenure_months"] - 18)/12) + np.random.normal(0, 0.05, size=P.n_customers)
customers["loyalty_score"] = customers["loyalty_score"].clip(0,1)
customers.to_csv(os.path.join(RAW_DIR, "customers.csv"), index=False)

# --- products ---
products = pd.DataFrame({
    "product_id": np.arange(1, P.n_products + 1),
    "category": np.random.choice(CATEGORIES, size=P.n_products, p=[0.32, 0.28, 0.12, 0.28]),
})
# prices & margins by category
cat_price_mu = {
    "Snacks & Candy": 2.25,
    "Beverages": 2.75,
    "Tobacco / Nicotine Alternatives": 9.50,
    "Household Essentials": 6.50,
}
cat_margin_mu = {
    "Snacks & Candy": 0.42,
    "Beverages": 0.38,
    "Tobacco / Nicotine Alternatives": 0.30,
    "Household Essentials": 0.35,
}
products["base_price"] = products["category"].map(cat_price_mu) * np.random.lognormal(mean=0, sigma=0.25, size=P.n_products)
products["base_price"] = products["base_price"].clip(0.79, 29.99).round(2)
products["base_margin"] = (products["category"].map(cat_margin_mu) + np.random.normal(0, 0.06, size=P.n_products)).clip(0.10, 0.70).round(3)
products["brand_type"] = np.random.choice(["National Brand", "Private Label"], size=P.n_products, p=[0.72, 0.28])
products.to_csv(os.path.join(RAW_DIR, "products.csv"), index=False)

# --- campaigns ---
start = datetime(2025, 8, 1)
campaigns = []
for i in range(1, P.n_campaigns + 1):
    c_start = start + timedelta(days=int(np.random.uniform(0, P.days-21)))
    duration = int(np.random.choice([7, 10, 14, 21], p=[0.35, 0.25, 0.25, 0.15]))
    c_end = c_start + timedelta(days=duration)
    cat = np.random.choice(CATEGORIES, p=[0.30, 0.28, 0.12, 0.30])
    channel = np.random.choice(CHANNELS, p=[0.30, 0.30, 0.25, 0.15])
    mech = np.random.choice(MECHANICS, p=[0.35, 0.35, 0.15, 0.15])
    discount_depth = float(np.random.choice([0.05,0.10,0.15,0.20,0.25,0.30], p=[0.12,0.22,0.22,0.20,0.14,0.10]))
    spend = float(np.random.lognormal(mean=10.2, sigma=0.5))  # synthetic $ spend
    campaigns.append([i, f"CAM_{i:03d}", c_start.date(), c_end.date(), cat, channel, mech, discount_depth, round(spend,2)])

campaigns = pd.DataFrame(campaigns, columns=[
    "campaign_id","campaign_code","start_date","end_date","category","channel","mechanic","discount_depth","media_spend"
])
campaigns.to_csv(os.path.join(RAW_DIR, "campaigns.csv"), index=False)

# --- offers (campaign x segment targeting) ---
offers = []
offer_id = 1
for _, c in campaigns.iterrows():
    # choose 2-3 segments to target
    tgt = np.random.choice(SEGMENTS, size=np.random.choice([2,3]), replace=False)
    for s in tgt:
        # segment fit influences response
        fit = {"Value Seekers": 1.05, "Deal Hunters": 1.10, "Convenience Loyalists": 0.95, "Habitual Buyers": 0.9}[s]
        offers.append([offer_id, c["campaign_id"], s, float(fit)])
        offer_id += 1
offers = pd.DataFrame(offers, columns=["offer_id","campaign_id","target_segment","segment_fit"])
offers.to_csv(os.path.join(RAW_DIR, "offers.csv"), index=False)

# --- impressions (who saw what offer) ---
# each offer gets a set of targeted customers, with varying reach
impressions_rows = []
imp_id = 1
for _, o in offers.iterrows():
    seg = o["target_segment"]
    seg_customers = customers.loc[customers["segment"] == seg, "customer_id"].values
    reach = int(min(len(seg_customers), np.random.randint(1800, 5200)))
    chosen = np.random.choice(seg_customers, size=reach, replace=False)
    # impression date within campaign window
    c = campaigns.loc[campaigns["campaign_id"] == o["campaign_id"]].iloc[0]
    c_start = pd.to_datetime(c["start_date"])
    c_end = pd.to_datetime(c["end_date"])
    for cid in chosen:
        d = c_start + timedelta(days=int(np.random.uniform(0, max(1, (c_end-c_start).days))))
        impressions_rows.append([imp_id, int(o["offer_id"]), int(o["campaign_id"]), int(cid), d.date()])
        imp_id += 1

impressions = pd.DataFrame(impressions_rows, columns=["impression_id","offer_id","campaign_id","customer_id","impression_date"])
impressions.to_csv(os.path.join(RAW_DIR, "impressions.csv"), index=False)

# --- transactions ---
# baseline trips + incremental chance post impression if campaign works
tx_rows = []
tx_id = 1

# quick lookups
prod_by_cat = {c: products.loc[products["category"] == c, "product_id"].values for c in CATEGORIES}
price_lookup = products.set_index("product_id")["base_price"].to_dict()
margin_lookup = products.set_index("product_id")["base_margin"].to_dict()

date_range = [start + timedelta(days=i) for i in range(P.days)]
# per-customer baseline weekly trip rate depends on segment
seg_trip_rate = {"Value Seekers": 1.1, "Deal Hunters": 1.0, "Convenience Loyalists": 1.3, "Habitual Buyers": 0.8}

# map impressions by customer for faster simulation
imp_by_customer = impressions.groupby("customer_id").agg({
    "campaign_id": lambda x: list(x),
    "impression_date": lambda x: list(x)
}).to_dict(orient="index")

store_ids = stores["store_id"].values

for _, cust in customers.sample(frac=1.0, random_state=42).iterrows():
    cid = int(cust["customer_id"])
    seg = cust["segment"]
    home_store = int(cust["home_store_id"])
    baseline = seg_trip_rate[seg] + np.random.normal(0, 0.15)
    baseline = max(0.2, baseline)

    # simulate day-by-day visits (Poisson-ish)
    # convert weekly to daily probability
    daily_p = min(0.9, baseline / 7.0)

    # impressions for customer
    cust_imps = imp_by_customer.get(cid, None)
    # create a small boost window after impression for matched category
    boosts = []
    if cust_imps:
        for camp_id, imp_date in zip(cust_imps["campaign_id"], cust_imps["impression_date"]):
            c = campaigns.loc[campaigns["campaign_id"] == camp_id].iloc[0]
            boosts.append((pd.to_datetime(imp_date), int(camp_id), c["category"], float(c["discount_depth"])))

    for d in date_range:
        visit = np.random.rand() < daily_p
        if not visit:
            continue

        # store mostly home store, sometimes neighbor
        store = home_store if np.random.rand() < 0.86 else int(np.random.choice(store_ids))

        # decide basket size
        basket_items = int(np.random.choice([1,2,3,4,5,6], p=[0.20,0.24,0.20,0.16,0.12,0.08]))

        # category mix
        basket_cats = np.random.choice(CATEGORIES, size=basket_items, p=[0.33,0.27,0.10,0.30])

        # apply potential campaign-driven incrementality: if within 7 days after impression, boost probability of buying that category
        for i in range(basket_items):
            if not boosts:
                continue
            for (imp_dt, camp_id, camp_cat, depth) in boosts:
                if 0 <= (d - imp_dt).days <= 7:
                    # customer response influenced by base_response_rate and price sensitivity and depth and fit
                    resp_logit = (
                        -2.35
                        + 10.0 * float(cust["base_response_rate"])
                        + 0.9 * depth * float(cust["price_sensitivity"])
                        + 0.6 * float(cust["loyalty_score"])
                    )
                    if np.random.rand() < sigmoid(resp_logit):
                        basket_cats[i] = camp_cat

        # create transactions at line-item level
        for cat in basket_cats:
            pid = int(np.random.choice(prod_by_cat[cat]))
            base_price = price_lookup[pid]
            margin = margin_lookup[pid]

            # occasional discount
            discount = 0.0
            # if campaign boost happened, more likely to have discount
            if boosts and np.random.rand() < 0.20:
                discount = float(np.random.choice([0.05,0.10,0.15,0.20], p=[0.35,0.30,0.20,0.15]))
            # quantity
            qty = int(np.random.choice([1,2,3], p=[0.80,0.16,0.04]))
            price = round(base_price * (1 - discount), 2)
            revenue = round(price * qty, 2)
            gross_profit = round(revenue * margin, 2)

            tx_rows.append([tx_id, cid, store, d.date(), pid, cat, qty, base_price, discount, price, revenue, gross_profit])
            tx_id += 1

transactions = pd.DataFrame(tx_rows, columns=[
    "transaction_id","customer_id","store_id","date","product_id","category","quantity",
    "base_price","discount_applied","unit_price","revenue","gross_profit"
])
transactions.to_csv(os.path.join(RAW_DIR, "transactions.csv"), index=False)

# --- redemptions (proxy: if discounted purchase within 7d of impression of same category) ---
# This is synthetic; in real settings this is offer_id / coupon_id redemption.
impressions["impression_date"] = pd.to_datetime(impressions["impression_date"])
transactions["date"] = pd.to_datetime(transactions["date"])

# join to find potential redemption
tx_small = transactions.loc[transactions["discount_applied"] > 0].copy()
tx_small = tx_small.merge(customers[["customer_id","segment"]], on="customer_id", how="left")

# naive linking: find most recent impression in prior 7d for same customer and a campaign in same category
camp_cat = campaigns.set_index("campaign_id")["category"].to_dict()
impressions["camp_category"] = impressions["campaign_id"].map(camp_cat)

red_rows = []
rid = 1

# index impressions by customer for speed
imp_group = impressions.sort_values("impression_date").groupby("customer_id")

for (cid, grp) in imp_group:
    grp = grp.sort_values("impression_date")
    tx_c = tx_small.loc[tx_small["customer_id"] == cid]
    if tx_c.empty:
        continue
    for _, t in tx_c.iterrows():
        window = grp.loc[(grp["impression_date"] <= t["date"]) & (grp["impression_date"] >= t["date"] - timedelta(days=7))]
        # match category if possible
        window = window.loc[window["camp_category"] == t["category"]]
        if window.empty:
            continue
        chosen = window.iloc[-1]
        red_rows.append([rid, int(chosen["offer_id"]), int(chosen["campaign_id"]), int(cid), t["date"].date(), float(t["revenue"]), float(t["gross_profit"])])
        rid += 1

redemptions = pd.DataFrame(red_rows, columns=["redemption_id","offer_id","campaign_id","customer_id","redeem_date","revenue","gross_profit"])
redemptions.to_csv(os.path.join(RAW_DIR, "redemptions.csv"), index=False)

print("✅ Generated dummy data in data/raw/")
print("Files:", os.listdir(RAW_DIR))
