"""
Incrementality proxy reporting.

Method (practical):
- For each campaign, compare customers in targeted segment (treatment proxy) vs non-targeted (control proxy)
- Match by baseline 28d revenue bucket + segment (lightweight)
- Estimate lift in 7d revenue and gross profit around campaign window

Outputs:
- data/outputs/incrementality_campaign_summary.csv
"""

import os
import pandas as pd
import numpy as np

FEATURES_PATH = os.path.join("data","features","customer_campaign_features.parquet")
RAW_TX_PATH = os.path.join("data","raw","transactions.csv")
RAW_CAMP_PATH = os.path.join("data","raw","campaigns.csv")

def main():
    df = pd.read_parquet(FEATURES_PATH)
    tx = pd.read_csv(RAW_TX_PATH, parse_dates=["date"])
    camps = pd.read_csv(RAW_CAMP_PATH, parse_dates=["start_date","end_date"])

    # baseline bucket for coarse matching
    df["rev_28d_bucket"] = pd.qcut(df["rev_28d"].rank(method="first"), q=10, labels=False)

    out = []
    for cid, c in camps.iterrows():
        camp_id = int(c["campaign_id"])
        sub = df[df["campaign_id"] == camp_id].copy()
        if len(sub) < 1000:
            continue

        start = pd.to_datetime(c["start_date"])
        end = pd.to_datetime(c["end_date"])

        # define window revenue for 7 days after first impression date (proxy)
        # In real life: use impression-based attribution; here we use campaign calendar.
        w_start = start
        w_end = end + pd.Timedelta(days=7)

        tx_c = tx[(tx["date"] >= w_start) & (tx["date"] <= w_end)]
        tx_agg = tx_c.groupby("customer_id").agg(rev=("revenue","sum"), gp=("gross_profit","sum")).reset_index()

        sub = sub.merge(tx_agg, on="customer_id", how="left").fillna({"rev":0.0,"gp":0.0})

        treat = sub[sub["is_targeted_segment"] == 1]
        ctrl = sub[sub["is_targeted_segment"] == 0]

        if len(treat) < 300 or len(ctrl) < 300:
            continue

        # match by segment + bucket
        grp_cols = ["segment","rev_28d_bucket"]
        t_means = treat.groupby(grp_cols)[["rev","gp"]].mean()
        c_means = ctrl.groupby(grp_cols)[["rev","gp"]].mean()

        joined = t_means.join(c_means, lsuffix="_t", rsuffix="_c", how="inner")
        if joined.empty:
            continue

        joined["lift_rev"] = joined["rev_t"] - joined["rev_c"]
        joined["lift_gp"] = joined["gp_t"] - joined["gp_c"]

        # weight by treated counts per group
        weights = treat.groupby(grp_cols).size().reindex(joined.index).fillna(0).values
        if weights.sum() == 0:
            continue

        lift_rev = np.average(joined["lift_rev"].values, weights=weights)
        lift_gp  = np.average(joined["lift_gp"].values, weights=weights)

        # ROI proxy: incremental gross profit per media spend
        spend = float(c.get("media_spend", 0.0)) if "media_spend" in c else 0.0
        roi_gp = (lift_gp * len(treat)) / spend if spend > 0 else np.nan

        out.append({
            "campaign_id": camp_id,
            "campaign_code": c["campaign_code"],
            "category": c["category"],
            "channel": c["channel"],
            "mechanic": c["mechanic"],
            "discount_depth": c["discount_depth"],
            "media_spend": spend,
            "treated_customers": int(len(treat)),
            "control_customers": int(len(ctrl)),
            "avg_lift_rev_per_customer": float(lift_rev),
            "avg_lift_gp_per_customer": float(lift_gp),
            "incremental_gp_total_proxy": float(lift_gp * len(treat)),
            "roi_gp_proxy": float(roi_gp) if np.isfinite(roi_gp) else None
        })

    out_df = pd.DataFrame(out).sort_values(["roi_gp_proxy","incremental_gp_total_proxy"], ascending=False)
    os.makedirs(os.path.join("data","outputs"), exist_ok=True)
    out_path = os.path.join("data","outputs","incrementality_campaign_summary.csv")
    out_df.to_csv(out_path, index=False)
    print("✅ Wrote:", out_path)

if __name__ == "__main__":
    main()
