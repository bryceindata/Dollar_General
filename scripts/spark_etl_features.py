"""
PySpark ETL + feature engineering.

Goal: build a model-ready table at (customer_id, campaign_id) granularity:
- exposure counts
- recent spend by category
- tenure, loyalty, segment
- campaign attributes (channel, mechanic, discount depth, category)
- target: responded_7d (proxy derived from redemption within 7d)

Outputs:
- data/processed/events_parquet/
- data/features/customer_campaign_features.parquet
"""

import os
import yaml
from pyspark.sql import SparkSession, functions as F, Window

CONFIG_PATH = os.path.join("config", "config.yaml")

def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main():
    cfg = load_config()
    raw = cfg["paths"]["raw"]
    processed = cfg["paths"]["processed"]
    features = cfg["paths"]["features"]

    spark = (
        SparkSession.builder
        .appName(cfg["spark"]["app_name"])
        .master(cfg["spark"]["master"])
        .getOrCreate()
    )

    # Read raw
    customers = spark.read.option("header", True).csv(os.path.join(raw, "customers.csv"), inferSchema=True)
    campaigns  = spark.read.option("header", True).csv(os.path.join(raw, "campaigns.csv"), inferSchema=True)
    offers     = spark.read.option("header", True).csv(os.path.join(raw, "offers.csv"), inferSchema=True)
    imps       = spark.read.option("header", True).csv(os.path.join(raw, "impressions.csv"), inferSchema=True)
    tx         = spark.read.option("header", True).csv(os.path.join(raw, "transactions.csv"), inferSchema=True)
    reds       = spark.read.option("header", True).csv(os.path.join(raw, "redemptions.csv"), inferSchema=True)

    # Parse dates
    campaigns = campaigns.withColumn("start_date", F.to_date("start_date")).withColumn("end_date", F.to_date("end_date"))
    imps = imps.withColumn("impression_date", F.to_date("impression_date"))
    tx = tx.withColumn("date", F.to_date("date"))
    reds = reds.withColumn("redeem_date", F.to_date("redeem_date"))

    # --- Exposure metrics ---
    exposure = (
        imps.groupBy("customer_id", "campaign_id")
        .agg(
            F.count("*").alias("impressions"),
            F.min("impression_date").alias("first_impression_date"),
            F.max("impression_date").alias("last_impression_date"),
        )
    )

    # --- Recent spend features (last 28 days prior to last impression) ---
    # Join tx to exposure using windowed date condition
    tx_sel = tx.select("customer_id","date","category","revenue","gross_profit")

    joined = (
        exposure.join(tx_sel, on="customer_id", how="left")
        .withColumn("days_from_last_imp", F.datediff(F.col("last_impression_date"), F.col("date")))
        .where((F.col("days_from_last_imp") >= 0) & (F.col("days_from_last_imp") <= 28))
    )

    spend28 = (
        joined.groupBy("customer_id","campaign_id")
        .agg(
            F.sum("revenue").alias("rev_28d"),
            F.sum("gross_profit").alias("gp_28d"),
            F.avg("revenue").alias("avg_basketline_rev_28d"),
            F.count("*").alias("basket_lines_28d"),
        )
    )

    # category-specific spend (pivot)
    spend_cat = (
        joined.groupBy("customer_id","campaign_id","category")
        .agg(F.sum("revenue").alias("rev_28d_cat"))
        .groupBy("customer_id","campaign_id")
        .pivot("category")
        .sum("rev_28d_cat")
    )
    # fill nulls
    spend_cat = spend_cat.fillna(0)

    # --- Target: responded_7d (proxy based on redemption) ---
    responded = (
        reds.groupBy("customer_id","campaign_id")
        .agg(F.max(F.lit(1)).alias("responded_7d"))
    )

    # --- Campaign + offer targeting ---
    # add campaign attributes
    camp = campaigns.select("campaign_id","category","channel","mechanic","discount_depth","media_spend","start_date","end_date")

    # offer table indicates target segment for a campaign (multiple rows per campaign)
    # we keep "is_targeted_segment" by joining customers
    offer_seg = offers.select("campaign_id", F.col("target_segment").alias("target_segment"), "segment_fit")

    # combine
    feats = (
        exposure
        .join(customers.select("customer_id","segment","tenure_months","price_sensitivity","base_response_rate","household_size","loyalty_score"), on="customer_id", how="left")
        .join(camp, on="campaign_id", how="left")
        .join(spend28, on=["customer_id","campaign_id"], how="left")
        .join(spend_cat, on=["customer_id","campaign_id"], how="left")
        .join(responded, on=["customer_id","campaign_id"], how="left")
    ).fillna({
        "rev_28d": 0.0,
        "gp_28d": 0.0,
        "avg_basketline_rev_28d": 0.0,
        "basket_lines_28d": 0,
        "responded_7d": 0
    })

    # is targeted segment?
    # if customer segment appears in offers for that campaign
    seg_match = (
        customers.select("customer_id","segment")
        .join(offer_seg, customers["segment"] == offer_seg["target_segment"], how="inner")
        .select("customer_id","campaign_id", F.max("segment_fit").alias("segment_fit"))
        .groupBy("customer_id","campaign_id").agg(F.max("segment_fit").alias("segment_fit"))
    )

    feats = feats.join(seg_match, on=["customer_id","campaign_id"], how="left").fillna({"segment_fit": 0.0})
    feats = feats.withColumn("is_targeted_segment", F.when(F.col("segment_fit") > 0, F.lit(1)).otherwise(F.lit(0)))

    # --- Save outputs ---
    os.makedirs(processed, exist_ok=True)
    os.makedirs(features, exist_ok=True)

    feats.write.mode("overwrite").parquet(os.path.join(features, "customer_campaign_features.parquet"))
    exposure.write.mode("overwrite").parquet(os.path.join(processed, "exposure.parquet"))

    spark.stop()
    print("✅ Wrote features to data/features/customer_campaign_features.parquet")

if __name__ == "__main__":
    main()
