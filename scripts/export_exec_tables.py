"""Export a few executive-ready tables (CSV) for Power BI / PowerPoint."""
import os
import pandas as pd

os.makedirs(os.path.join("data","outputs"), exist_ok=True)

inc_path = os.path.join("data","outputs","incrementality_campaign_summary.csv")
scored_path = os.path.join("data","outputs","scored_sample.csv")

if os.path.exists(inc_path):
    inc = pd.read_csv(inc_path)
    inc.head(50).to_csv(os.path.join("data","outputs","exec_top_campaigns.csv"), index=False)

if os.path.exists(scored_path):
    df = pd.read_csv(scored_path)
    seg = df.groupby(["segment","category"]).agg(
        avg_propensity=("propensity_score","mean"),
        n=("customer_id","count")
    ).reset_index().sort_values("avg_propensity", ascending=False)
    seg.to_csv(os.path.join("data","outputs","exec_segment_response.csv"), index=False)

print("✅ Exported exec tables to data/outputs/")
