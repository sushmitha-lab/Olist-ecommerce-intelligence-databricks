# Olist E-Commerce Intelligence Platform

An end-to-end data engineering and ML project built on **Databricks** using the **Medallion Architecture** (Bronze → Silver → Gold Delta Lake layers), with **MLflow** experiment tracking and model registry for customer return prediction.

**Stack:** Databricks · Delta Lake · PySpark · MLflow · Unity Catalog · Python · scikit-learn

---

## What This Project Does

Transforms raw Brazilian e-commerce transaction data (Olist public dataset) into a governed, layered analytical foundation, then trains and tracks multiple ML models to predict whether a customer will make a repeat purchase.

**Business question:** Given only what we know from a customer's first order — their delivery experience, review score, order value, and purchase timing — can we predict whether they'll return?

---

## Architecture

```
Raw CSV Files (9 tables, 100K+ orders)
        │
        ▼
  Bronze Layer (Delta Lake)         01_bronze_layer.ipynb
  └── 9 raw Delta tables, data preserved exactly as ingested
        │
        ▼
  Silver Layer (Delta Lake)         02_silver_layer.ipynb
  └── Cleaned, typed, deduplicated
  └── Derived columns: delivery_delay_days, is_delivered,
      is_negative_review, total_item_value
        │
        ▼
  Gold Layer (Delta Lake)           03_gold_layer.ipynb
  └── First-order-only customer features (leak-free)
  └── ML-ready: one row per customer with behavioral signals
        │
        ▼
  MLflow Experiment Tracking        04_ml_mlflow.ipynb
  └── 3 models compared: Logistic Regression, Random Forest,
      Gradient Boosting
  └── Best model registered in MLflow Model Registry
```

---

## Key Engineering Decisions

**1. First-order-only feature engineering**
Initial modeling with aggregated customer features (total orders, total spend) produced perfect AUC scores — a classic data leakage issue, since these features directly encode the target variable. The fix: rebuild the Gold layer using only features observable from a customer's *first* purchase, which is what would actually be available at prediction time in a real system.

**2. All-VARCHAR Bronze ingestion**
Raw CSV data lands in Bronze with every column cast to VARCHAR, ensuring no ingestion failures on malformed values. Type casting and business logic happen downstream in Silver, using `try_cast` for safe conversion (e.g., review scores with timestamp values instead of integers).

**3. Class imbalance handling**
Only 3.5% of customers make a repeat purchase. Models trained with `class_weight='balanced'` to avoid the naive baseline of predicting "one-time customer" for everyone.

**4. Honest model performance**
Final ROC-AUC scores range from 0.587 to 0.624 — modest but genuine. Predicting return behavior from a single purchase is a hard problem; the low correlation between first-order features and the target (max 0.046) confirms there's limited signal available without longitudinal data.

---

## Dataset

**Brazilian E-Commerce Public Dataset by Olist** — 100K orders from 2016-2018, 9 related tables covering orders, customers, products, payments, reviews, sellers, and geolocation.

Source: [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

---

## Results

| Model | ROC-AUC | F1 | Precision | Recall |
|---|---|---|---|---|
| Logistic Regression | 0.587 | 0.080 | 0.044 | 0.414 |
| Random Forest | 0.617 | 0.089 | 0.681 | 0.048 |
| **Gradient Boosting** | **0.624** | 0.051 | 0.462 | 0.027 |

**Winner:** Gradient Boosting registered in MLflow Model Registry as `olist_customer_return_predictor` Version 1.

---

## Notebooks

| Notebook | Description |
|---|---|
| `01_bronze_layer.ipynb` | Ingest 9 raw CSVs into Delta tables via Unity Catalog Volumes |
| `02_silver_layer.ipynb` | Clean, type-cast, deduplicate, and enrich Bronze tables |
| `03_gold_layer.ipynb` | Build first-order customer feature table for ML |
| `04_ml_mlflow.ipynb` | Train 3 models, track experiments in MLflow, register best model |

---

## How to Run

1. Upload the Olist CSV files to a Databricks Unity Catalog Volume
2. Update the `VOLUME_PATH`, `BRONZE_DB`, `SILVER_DB`, `GOLD_DB` variables in each notebook to match your catalog/schema names
3. Run notebooks in order: `01` → `02` → `03` → `04`
4. View MLflow experiments and registered model in the Databricks ML sidebar
