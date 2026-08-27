# Week 2 - Logistics Data Collection, Cleaning and Preprocessing

## Project Overview
This project demonstrates a Python-based preprocessing pipeline for logistics analysis using the **Brazilian E-Commerce Public Dataset by Olist**.

The Week 2 objective is to transform raw logistics/e-commerce data into a cleaner, analysis-ready dataset while documenting decisions around missing values, duplicates, data types, invalid timestamps, outliers, feature engineering, and numerical scaling.

## Dataset
Source: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

The dataset contains approximately 100,000 orders from 2016-2018 and includes order status, timestamps, customer and seller locations, product attributes, freight information, payments, reviews, and geolocation data.

## Main Preprocessing Steps
1. Load and inspect raw CSV files.
2. Audit missing values and duplicates.
3. Convert timestamp columns to datetime.
4. Separate delivered orders for delivery-time KPIs.
5. Handle numeric missing values using a documented median strategy where appropriate.
6. Validate duplicate keys and logical date relationships.
7. Engineer delivery duration, delay, late-order flag, and calendar features.
8. Detect potential outliers using the IQR method.
9. Aggregate item-level freight before merging with order-level data.
10. Create freight-to-price ratio.
11. Standardize modeling variables with `StandardScaler`.
12. Demonstrate Min-Max scaling when a 0-1 range is required.
13. Export cleaned/preprocessed outputs.

## Repository Structure
```text
Week-2-logistics-data-intern/
├── logistics_preprocessing.py
├── requirements.txt
├── README.md
└── Week_2_Logistics_Data_Preprocessing_Report.docx
```

Raw Olist CSV files are intentionally not committed. Download them from the source above and place them in a local `data/` folder before running the script.

## Run
```bash
pip install -r requirements.txt
python logistics_preprocessing.py
```

## Important Methodology Notes
- Missing timestamps are not automatically filled because an unknown operational event should not be fabricated.
- Outliers are flagged for investigation rather than automatically deleted.
- Item-level data is aggregated before joining to order-level data to avoid row multiplication.
- For machine-learning workflows, scalers should be fitted only on training data and then applied to validation/test data.
- Historical customer reviews and actual delivery timestamps should not be used as predictive features when predicting delivery risk before delivery.

## Learning Outcomes
- Understand why data preparation is critical in logistics analytics.
- Apply Pandas-based cleaning techniques.
- Detect and document outliers.
- Engineer logistics features.
- Understand standardization vs. normalization.
- Prevent data leakage and join-related errors.
- Build a reproducible preprocessing pipeline.

## Week 2 Deliverable
The included DOCX report explains the complete methodology, including the business scenario, data collection simulation, data-quality issues, cleaning decisions, normalization techniques, Python examples, validation controls, and reflection on data quality.
