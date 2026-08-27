"""
Week 2 - Logistics Data Collection, Cleaning and Preprocessing
Reference dataset: Olist Brazilian E-Commerce Public Dataset

Expected input folder:
    data/
        olist_orders_dataset.csv
        olist_order_items_dataset.csv
        olist_customers_dataset.csv
        olist_sellers_dataset.csv
        olist_products_dataset.csv
        olist_order_reviews_dataset.csv

The script is intentionally modular so each stage can be inspected independently.
"""

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

# 1. DATA COLLECTION / LOADING
orders = pd.read_csv(DATA_DIR / "olist_orders_dataset.csv")
items = pd.read_csv(DATA_DIR / "olist_order_items_dataset.csv")
customers = pd.read_csv(DATA_DIR / "olist_customers_dataset.csv")
sellers = pd.read_csv(DATA_DIR / "olist_sellers_dataset.csv")
products = pd.read_csv(DATA_DIR / "olist_products_dataset.csv")
reviews = pd.read_csv(DATA_DIR / "olist_order_reviews_dataset.csv")

print("Orders shape:", orders.shape)
print("Items shape:", items.shape)

# 2. INITIAL DATA QUALITY AUDIT
print("\nMissing values:")
print(orders.isna().sum().sort_values(ascending=False))

print("\nDuplicate rows:", orders.duplicated().sum())
print("\nOrder status:")
print(orders["order_status"].value_counts(dropna=False))

# 3. DATETIME CONVERSION
date_cols = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]

for col in date_cols:
    orders[col] = pd.to_datetime(orders[col], errors="coerce")

# 4. MISSING-VALUE HANDLING
# Delivered timestamp is required for delivery-time KPIs.
# Non-delivered orders are retained for lifecycle analysis but excluded
# from delivered-order duration calculations.
delivered = orders.loc[
    orders["order_delivered_customer_date"].notna()
].copy()

numeric_cols = delivered.select_dtypes(include=np.number).columns
for col in numeric_cols:
    if delivered[col].isna().any():
        delivered[col] = delivered[col].fillna(delivered[col].median())

# 5. DUPLICATE / KEY CHECK
duplicate_order_ids = delivered["order_id"].duplicated().sum()
print("\nDuplicate order IDs in delivered dataset:", duplicate_order_ids)

# 6. FEATURE ENGINEERING
delivered["delivery_days"] = (
    delivered["order_delivered_customer_date"]
    - delivered["order_purchase_timestamp"]
).dt.total_seconds() / 86400

delivered["delay_days"] = (
    delivered["order_delivered_customer_date"]
    - delivered["order_estimated_delivery_date"]
).dt.total_seconds() / 86400

delivered["is_late"] = (delivered["delay_days"] > 0).astype(int)
delivered["purchase_month"] = delivered["order_purchase_timestamp"].dt.month
delivered["purchase_dayofweek"] = delivered["order_purchase_timestamp"].dt.dayofweek

# 7. BASIC LOGICAL-ERROR CHECKS
invalid_duration = delivered["delivery_days"] < 0
print("Negative delivery durations:", invalid_duration.sum())
delivered.loc[invalid_duration, "delivery_days"] = np.nan

# 8. OUTLIER DETECTION USING IQR
def iqr_bounds(series):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr

low, high = iqr_bounds(delivered["delivery_days"].dropna())
outliers = delivered[
    (delivered["delivery_days"] < low) |
    (delivered["delivery_days"] > high)
].copy()

print(f"Delivery-time IQR bounds: {low:.2f} to {high:.2f}")
print("Potential delivery-time outliers:", len(outliers))
outliers.to_csv(OUTPUT_DIR / "delivery_time_outliers.csv", index=False)

# 9. MERGE ORDER-LEVEL DATA WITH ITEM-LEVEL FREIGHT
# Aggregate first so item-level rows do not multiply order-level records.
item_agg = (
    items.groupby("order_id", as_index=False)
    .agg(
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        item_count=("order_item_id", "count")
    )
)

analysis_df = delivered.merge(item_agg, on="order_id", how="left")

analysis_df["freight_ratio"] = np.where(
    analysis_df["total_price"] > 0,
    analysis_df["total_freight"] / analysis_df["total_price"],
    np.nan
)

# 10. NORMALIZATION / STANDARDIZATION
# In production ML workflows, fit the scaler on training data only.
scale_cols = [
    "delivery_days",
    "delay_days",
    "total_price",
    "total_freight",
    "item_count",
]

model_df = analysis_df[scale_cols].dropna().copy()

standard_scaler = StandardScaler()
standardized = standard_scaler.fit_transform(model_df)
standardized_df = pd.DataFrame(
    standardized,
    columns=[f"{c}_zscore" for c in scale_cols],
    index=model_df.index
)

minmax_scaler = MinMaxScaler()
minmax = minmax_scaler.fit_transform(model_df)
minmax_df = pd.DataFrame(
    minmax,
    columns=[f"{c}_minmax" for c in scale_cols],
    index=model_df.index
)

# 11. KPI BASELINE
on_time_rate = (1 - analysis_df["is_late"].mean()) * 100
avg_delivery = analysis_df["delivery_days"].mean()
avg_delay_late = analysis_df.loc[
    analysis_df["is_late"] == 1, "delay_days"
].mean()

print(f"\nOn-time delivery rate: {on_time_rate:.2f}%")
print(f"Average delivery time: {avg_delivery:.2f} days")
print(f"Average delay among late orders: {avg_delay_late:.2f} days")

# 12. SAVE CLEANED DATA
cleaned = pd.concat(
    [
        analysis_df.reset_index(drop=True),
        standardized_df.reset_index(drop=True),
        minmax_df.reset_index(drop=True),
    ],
    axis=1,
)

cleaned.to_csv(OUTPUT_DIR / "logistics_preprocessed_sample.csv", index=False)
print("\nPreprocessing complete. Outputs saved in:", OUTPUT_DIR)
