from pathlib import Path

code = r'''"""
Title:
    Pseudocode Framework for Digital Wallet Transaction Performance Analytics

Purpose:
    This script-style pseudocode documents the complete analytical workflow used for a
    journal-submission study on digital wallet transaction reliability, revenue leakage,
    and digital transformation performance.

Study Context:
    The workflow is designed for a transaction-level digital wallet dataset containing
    5,000 transaction records and 16 raw fields. Each row represents one wallet
    transaction between a user and a merchant. The objective is to convert raw
    payment logs into research-ready analytical tables, transaction performance KPIs,
    and segment-level risk indicators.

Primary Research Objective:
    To evaluate how digital wallet transaction data can be transformed into operational
    and scholarly indicators of digital payment performance, including:
        1. transaction success rate,
        2. failure rate,
        3. pending rate,
        4. successful transaction volume,
        5. failed transaction amount / potential revenue leakage,
        6. payment-method-level risk,
        7. product-category-level risk,
        8. monthly digital payment performance trends.

Notes for Journal Submission:
    This file is written as detailed pseudocode with Python-like syntax. It can be
    converted into an executable Python script by replacing placeholders such as
    DATA_PATH and OUTPUT_DIR with real paths and by uncommenting the relevant
    implementation lines.
"""


# =============================================================================
# 0. IMPORT REQUIRED LIBRARIES
# =============================================================================

"""
Rationale:
    pandas is used for tabular data manipulation.
    numpy is used for numerical operations.
    pathlib is used for file path management.
    matplotlib or seaborn can be added for visualization if required.
"""

import pandas as pd
import numpy as np
from pathlib import Path


# =============================================================================
# 1. DEFINE STUDY CONFIGURATION
# =============================================================================

"""
Purpose:
    Centralize file paths, column names, and threshold values so that the workflow
    is reproducible and easy to audit.

Inputs:
    DATA_PATH:
        Path to the raw Kaggle digital wallet transaction CSV file.

    OUTPUT_DIR:
        Directory where cleaned datasets, dimensional tables, KPI tables, and
        reproducibility artifacts will be saved.

    HIGH_RISK_MULTIPLIER:
        Threshold used to define whether a product category is considered high-risk.
        In this study, a category is high-risk if its failure rate is greater than
        1.5 times the average category failure rate.

Expected Raw Dataset Fields:
    idx,
    transaction_id,
    user_id,
    transaction_date,
    product_category,
    product_name,
    merchant_name,
    product_amount,
    transaction_fee,
    cashback,
    loyalty_points,
    payment_method,
    transaction_status,
    merchant_id,
    device_type,
    location
"""

DATA_PATH = Path("digital_wallet_transactions.csv")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HIGH_RISK_MULTIPLIER = 1.5

EXPECTED_COLUMNS = [
    "idx",
    "transaction_id",
    "user_id",
    "transaction_date",
    "product_category",
    "product_name",
    "merchant_name",
    "product_amount",
    "transaction_fee",
    "cashback",
    "loyalty_points",
    "payment_method",
    "transaction_status",
    "merchant_id",
    "device_type",
    "location",
]


# =============================================================================
# 2. LOAD RAW DATASET
# =============================================================================

"""
Purpose:
    Import the raw transaction-level dataset into a DataFrame.

Pseudocode:
    1. Read CSV from DATA_PATH.
    2. Store it as df_raw.
    3. Record dataset shape.
    4. Display column names for validation.
    5. Compare actual columns with EXPECTED_COLUMNS.
    6. Raise a warning if columns are missing.

Journal Reporting:
    The paper should report the raw dataset size:
        - number of rows,
        - number of columns,
        - unit of observation,
        - meaning of one row.
"""

df_raw = pd.read_csv(DATA_PATH)

raw_row_count = df_raw.shape[0]
raw_column_count = df_raw.shape[1]

print("Raw dataset shape:", df_raw.shape)
print("Raw columns:", df_raw.columns.tolist())

missing_expected_columns = set(EXPECTED_COLUMNS) - set(df_raw.columns)
extra_columns = set(df_raw.columns) - set(EXPECTED_COLUMNS)

if missing_expected_columns:
    print("WARNING: Missing expected columns:", missing_expected_columns)

if extra_columns:
    print("NOTE: Extra columns present:", extra_columns)


# =============================================================================
# 3. INITIAL DATA EXPLORATION AND QUALITY AUDIT
# =============================================================================

"""
Purpose:
    Perform a basic quality audit before cleaning. This helps justify preprocessing
    decisions in the methodology section of the journal paper.

Steps:
    1. Check data types.
    2. Count missing values by column.
    3. Summarize numeric variables.
    4. Count distinct values in key categorical variables.
    5. Check transaction status distribution.
    6. Validate uniqueness of transaction identifiers.

Key Checks:
    - transaction_id should ideally be unique.
    - product_amount should be positive.
    - transaction_status should contain expected values such as:
        Successful, Failed, Pending.
    - payment_method should contain meaningful categories such as:
        Bank Transfer, Debit Card, UPI, Credit Card, Wallet Balance.
"""

print("\nData types:")
print(df_raw.dtypes)

print("\nMissing values by column:")
print(df_raw.isna().sum())

print("\nNumeric summary:")
print(df_raw.describe(include=[np.number]))

print("\nCategorical summary:")
categorical_columns_to_profile = [
    "transaction_status",
    "payment_method",
    "product_category",
    "merchant_name",
    "device_type",
    "location",
]

for col in categorical_columns_to_profile:
    if col in df_raw.columns:
        print(f"\nTop values for {col}:")
        print(df_raw[col].value_counts(dropna=False).head(20))

duplicate_transaction_count = df_raw["transaction_id"].duplicated().sum()
print("\nDuplicate transaction_id count:", duplicate_transaction_count)


# =============================================================================
# 4. DATA CLEANING
# =============================================================================

"""
Purpose:
    Convert the raw dataset into a clean analytical dataset.

Cleaning Operations:
    1. Copy raw data to avoid modifying the original DataFrame.
    2. Remove artificial index column named idx.
    3. Convert transaction_date into datetime format.
    4. Convert monetary fields into numeric format.
    5. Drop rows with missing critical identifiers.
    6. Remove transactions with non-positive product_amount.
    7. Standardize categorical string columns by trimming whitespace.
    8. Validate final row count.

Critical Identifiers:
    - transaction_id,
    - user_id,
    - merchant_id,
    - transaction_date,
    - product_amount.

Rationale:
    These identifiers are necessary for row-level validity, time-based analysis,
    merchant-level analysis, and revenue calculation.
"""

df = df_raw.copy()

if "idx" in df.columns:
    df = df.drop(columns=["idx"])

df["transaction_date"] = pd.to_datetime(df["transaction_date"], errors="coerce")

numeric_columns = [
    "product_amount",
    "transaction_fee",
    "cashback",
    "loyalty_points",
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

critical_columns = [
    "transaction_id",
    "user_id",
    "merchant_id",
    "transaction_date",
    "product_amount",
]

df = df.dropna(subset=critical_columns)

df = df[df["product_amount"] > 0]

string_columns = df.select_dtypes(include=["object"]).columns.tolist()
for col in string_columns:
    df[col] = df[col].astype(str).str.strip()

clean_row_count = df.shape[0]
clean_column_count = df.shape[1]

print("\nCleaned dataset shape:", df.shape)


# =============================================================================
# 5. FEATURE ENGINEERING
# =============================================================================

"""
Purpose:
    Create analytical variables required for KPI calculation, temporal aggregation,
    dashboarding, and risk segmentation.

Date Features:
    date:
        Calendar date extracted from transaction_date.
    year:
        Year of transaction.
    month:
        Month number.
    day_of_week:
        Day name, useful for behavioral analysis.
    hour:
        Hour of day, useful for intra-day transaction analysis.
    month_year:
        Year-month label used for monthly KPI reporting.

Outcome Flags:
    is_success:
        1 if transaction_status is Successful, else 0.
    is_failed:
        1 if transaction_status is Failed, else 0.
    is_pending:
        1 if transaction_status is Pending, else 0.

Fee Feature:
    fee_rate_pct:
        transaction_fee divided by product_amount multiplied by 100.

Research Use:
    These engineered features convert operational fields into measurable variables
    that can be directly used in the Results section of the paper.
"""

df["date"] = df["transaction_date"].dt.date
df["year"] = df["transaction_date"].dt.year
df["month"] = df["transaction_date"].dt.month
df["day_of_week"] = df["transaction_date"].dt.day_name()
df["hour"] = df["transaction_date"].dt.hour
df["month_year"] = df["transaction_date"].dt.to_period("M").astype(str)

df["is_success"] = (df["transaction_status"] == "Successful").astype(int)
df["is_failed"] = (df["transaction_status"] == "Failed").astype(int)
df["is_pending"] = (df["transaction_status"] == "Pending").astype(int)

df["fee_rate_pct"] = np.where(
    df["product_amount"] > 0,
    (df["transaction_fee"] / df["product_amount"]) * 100,
    np.nan,
)

print("\nFeature-engineered dataset shape:", df.shape)


# =============================================================================
# 6. CONSTRUCT DIMENSION TABLES
# =============================================================================

"""
Purpose:
    Convert the flat transaction table into a star schema.

Why Star Schema:
    A star schema is appropriate because it separates:
        - measurable events in a fact table,
        - descriptive business context in dimension tables.

Dimension Tables:
    dim_date:
        Stores date-level attributes.
    dim_user:
        Stores unique users.
    dim_merchant:
        Stores unique merchants.
    dim_payment:
        Stores payment method categories.
    dim_category:
        Stores product category values.
    dim_location:
        Stores transaction location categories.

Surrogate Keys:
    Each dimension is assigned an integer surrogate key. The fact table stores these
    keys instead of repeated text fields.
"""

dim_date = (
    df[["date", "year", "month", "day_of_week"]]
    .drop_duplicates()
    .sort_values("date")
    .reset_index(drop=True)
)
dim_date["date_key"] = dim_date.index + 1
dim_date = dim_date[["date_key", "date", "year", "month", "day_of_week"]]

dim_user = (
    df[["user_id"]]
    .drop_duplicates()
    .reset_index(drop=True)
)
dim_user["user_key"] = dim_user.index + 1
dim_user = dim_user[["user_key", "user_id"]]

dim_merchant = (
    df[["merchant_id", "merchant_name"]]
    .drop_duplicates()
    .reset_index(drop=True)
)
dim_merchant["merchant_key"] = dim_merchant.index + 1
dim_merchant = dim_merchant[["merchant_key", "merchant_id", "merchant_name"]]

dim_payment = (
    df[["payment_method"]]
    .drop_duplicates()
    .reset_index(drop=True)
)
dim_payment["payment_method_key"] = dim_payment.index + 1
dim_payment = dim_payment[["payment_method_key", "payment_method"]]

dim_category = (
    df[["product_category"]]
    .drop_duplicates()
    .reset_index(drop=True)
)
dim_category["category_key"] = dim_category.index + 1
dim_category = dim_category[["category_key", "product_category"]]

dim_location = (
    df[["location"]]
    .drop_duplicates()
    .reset_index(drop=True)
)
dim_location["location_key"] = dim_location.index + 1
dim_location = dim_location[["location_key", "location"]]

print("\nDimension table shapes:")
print("dim_date:", dim_date.shape)
print("dim_user:", dim_user.shape)
print("dim_merchant:", dim_merchant.shape)
print("dim_payment:", dim_payment.shape)
print("dim_category:", dim_category.shape)
print("dim_location:", dim_location.shape)


# =============================================================================
# 7. CONSTRUCT FACT TABLE
# =============================================================================

"""
Purpose:
    Build the central fact_transactions table.

Fact Table Grain:
    One row per transaction.

Fact Table Keys:
    - date_key,
    - user_key,
    - merchant_key,
    - payment_method_key,
    - category_key,
    - location_key.

Fact Table Measures:
    - product_amount,
    - transaction_fee,
    - cashback,
    - loyalty_points,
    - is_success,
    - is_failed,
    - is_pending.

Journal Explanation:
    The fact table supports KPI aggregation while dimension tables support slicing
    by date, merchant, user, payment method, category, and location.
"""

df_fact = df.copy()

df_fact = df_fact.merge(dim_date[["date_key", "date"]], on="date", how="left")
df_fact = df_fact.merge(dim_user, on="user_id", how="left")
df_fact = df_fact.merge(dim_merchant, on=["merchant_id", "merchant_name"], how="left")
df_fact = df_fact.merge(dim_payment, on="payment_method", how="left")
df_fact = df_fact.merge(dim_category, on="product_category", how="left")
df_fact = df_fact.merge(dim_location, on="location", how="left")

fact_transactions = df_fact[
    [
        "transaction_id",
        "date_key",
        "user_key",
        "merchant_key",
        "payment_method_key",
        "category_key",
        "location_key",
        "product_amount",
        "transaction_fee",
        "cashback",
        "loyalty_points",
        "is_success",
        "is_failed",
        "is_pending",
    ]
].copy()

print("\nFact table shape:", fact_transactions.shape)


# =============================================================================
# 8. OVERALL TRANSACTION PERFORMANCE KPIs
# =============================================================================

"""
Purpose:
    Calculate overall transaction status metrics.

Metrics:
    total_transactions:
        Number of transactions.
    successful_transactions:
        Number of completed transactions.
    failed_transactions:
        Number of failed transactions.
    pending_transactions:
        Number of pending transactions.
    success_rate:
        successful_transactions / total_transactions.
    failure_rate:
        failed_transactions / total_transactions.
    pending_rate:
        pending_transactions / total_transactions.
    successful_volume:
        Sum of product_amount for successful transactions.
    failed_amount:
        Sum of product_amount for failed transactions.
    pending_amount:
        Sum of product_amount for pending transactions.
"""

total_transactions = fact_transactions["transaction_id"].count()
successful_transactions = fact_transactions["is_success"].sum()
failed_transactions = fact_transactions["is_failed"].sum()
pending_transactions = fact_transactions["is_pending"].sum()

success_rate = successful_transactions / total_transactions
failure_rate = failed_transactions / total_transactions
pending_rate = pending_transactions / total_transactions

successful_volume = fact_transactions.loc[
    fact_transactions["is_success"] == 1, "product_amount"
].sum()

failed_amount = fact_transactions.loc[
    fact_transactions["is_failed"] == 1, "product_amount"
].sum()

pending_amount = fact_transactions.loc[
    fact_transactions["is_pending"] == 1, "product_amount"
].sum()

overall_kpi = pd.DataFrame(
    [
        {
            "total_transactions": total_transactions,
            "successful_transactions": successful_transactions,
            "failed_transactions": failed_transactions,
            "pending_transactions": pending_transactions,
            "success_rate": success_rate,
            "failure_rate": failure_rate,
            "pending_rate": pending_rate,
            "successful_volume": successful_volume,
            "failed_amount_or_leakage": failed_amount,
            "pending_amount": pending_amount,
        }
    ]
)

print("\nOverall KPI:")
print(overall_kpi.round(4))


# =============================================================================
# 9. MONTHLY KPI CALCULATION
# =============================================================================

"""
Purpose:
    Calculate time-based digital payment performance metrics.

Steps:
    1. Join fact_transactions with dim_date.
    2. Group by year and month.
    3. Calculate total transactions.
    4. Calculate successful revenue volume.
    5. Calculate total amount.
    6. Calculate success, failure, and pending counts.
    7. Convert counts into rates.
    8. Calculate month-over-month growth in successful transaction volume.

Research Relevance:
    Monthly KPIs allow the paper to discuss digital wallet performance trends,
    growth fluctuations, and reliability over time.
"""

fact_with_date = fact_transactions.merge(
    dim_date[["date_key", "date", "year", "month"]],
    on="date_key",
    how="left",
)

monthly_kpi = (
    fact_with_date
    .groupby(["year", "month"], as_index=False)
    .agg(
        total_transactions=("transaction_id", "count"),
        total_amount=("product_amount", "sum"),
        success_count=("is_success", "sum"),
        failed_count=("is_failed", "sum"),
        pending_count=("is_pending", "sum"),
    )
)

monthly_success_volume = (
    fact_with_date[fact_with_date["is_success"] == 1]
    .groupby(["year", "month"], as_index=False)
    .agg(successful_volume=("product_amount", "sum"))
)

monthly_kpi = monthly_kpi.merge(
    monthly_success_volume,
    on=["year", "month"],
    how="left",
)

monthly_kpi["successful_volume"] = monthly_kpi["successful_volume"].fillna(0)

monthly_kpi["success_rate"] = (
    monthly_kpi["success_count"] / monthly_kpi["total_transactions"]
)
monthly_kpi["failure_rate"] = (
    monthly_kpi["failed_count"] / monthly_kpi["total_transactions"]
)
monthly_kpi["pending_rate"] = (
    monthly_kpi["pending_count"] / monthly_kpi["total_transactions"]
)

monthly_kpi["month_year"] = (
    monthly_kpi["year"].astype(str)
    + "-"
    + monthly_kpi["month"].astype(str).str.zfill(2)
)

monthly_kpi = monthly_kpi.sort_values(["year", "month"]).reset_index(drop=True)

monthly_kpi["revenue_mom_growth_pct"] = (
    monthly_kpi["successful_volume"].pct_change() * 100
)

print("\nMonthly KPI preview:")
print(monthly_kpi.head(12).round(4))


# =============================================================================
# 10. PAYMENT-METHOD-LEVEL RISK AND LEAKAGE ANALYSIS
# =============================================================================

"""
Purpose:
    Identify which payment methods are associated with higher transaction failure
    rates and larger failed transaction amounts.

Steps:
    1. Join fact_transactions with dim_payment.
    2. Group by payment_method.
    3. Calculate total amount, success count, failed count, pending count.
    4. Calculate failed amount.
    5. Calculate failure rate.
    6. Rank payment methods by failure rate and failed amount.

Interpretation:
    Payment methods with high failure rate may require technical investigation.
    Payment methods with high failed amount may require revenue-protection attention.
"""

fact_with_payment = fact_transactions.merge(
    dim_payment,
    on="payment_method_key",
    how="left",
)

payment_summary = (
    fact_with_payment
    .groupby("payment_method", as_index=False)
    .agg(
        total_transactions=("transaction_id", "count"),
        total_amount=("product_amount", "sum"),
        success_count=("is_success", "sum"),
        failed_count=("is_failed", "sum"),
        pending_count=("is_pending", "sum"),
    )
)

payment_failed_amount = (
    fact_with_payment[fact_with_payment["is_failed"] == 1]
    .groupby("payment_method", as_index=False)
    .agg(failed_amount=("product_amount", "sum"))
)

payment_summary = payment_summary.merge(
    payment_failed_amount,
    on="payment_method",
    how="left",
)

payment_summary["failed_amount"] = payment_summary["failed_amount"].fillna(0)

payment_summary["failure_rate"] = (
    payment_summary["failed_count"] / payment_summary["total_transactions"]
)

payment_summary["success_rate"] = (
    payment_summary["success_count"] / payment_summary["total_transactions"]
)

payment_summary = payment_summary.sort_values(
    ["failure_rate", "failed_amount"],
    ascending=[False, False],
).reset_index(drop=True)

print("\nPayment-method risk summary:")
print(payment_summary.round(4))


# =============================================================================
# 11. PRODUCT-CATEGORY-LEVEL RISK ANALYSIS
# =============================================================================

"""
Purpose:
    Identify product categories with unusually high transaction failure rates.

Steps:
    1. Join fact_transactions with dim_category.
    2. Group by product_category.
    3. Calculate transaction count, success count, failed count, pending count.
    4. Calculate category-level failure rate.
    5. Calculate average category failure rate.
    6. Define high-risk categories as those whose failure rate exceeds:
            HIGH_RISK_MULTIPLIER * average_category_failure_rate.
    7. Sort categories by failure rate.

Research Interpretation:
    Category-level analysis connects payment reliability to digital consumption
    contexts such as gaming, shopping, utilities, travel, and education.
"""

fact_with_category = fact_transactions.merge(
    dim_category,
    on="category_key",
    how="left",
)

category_summary = (
    fact_with_category
    .groupby("product_category", as_index=False)
    .agg(
        total_transactions=("transaction_id", "count"),
        success_count=("is_success", "sum"),
        failed_count=("is_failed", "sum"),
        pending_count=("is_pending", "sum"),
    )
)

category_summary["failure_rate"] = (
    category_summary["failed_count"] / category_summary["total_transactions"]
)

category_summary["success_rate"] = (
    category_summary["success_count"] / category_summary["total_transactions"]
)

average_category_failure_rate = category_summary["failure_rate"].mean()
high_risk_threshold = HIGH_RISK_MULTIPLIER * average_category_failure_rate

category_summary["high_risk_flag"] = (
    category_summary["failure_rate"] > high_risk_threshold
).astype(int)

high_risk_categories = (
    category_summary[category_summary["high_risk_flag"] == 1]
    .sort_values("failure_rate", ascending=False)
    .reset_index(drop=True)
)

category_summary = category_summary.sort_values(
    "failure_rate",
    ascending=False,
).reset_index(drop=True)

print("\nAverage category failure rate:", average_category_failure_rate)
print("High-risk threshold:", high_risk_threshold)

print("\nHigh-risk categories:")
print(high_risk_categories.round(4))


# =============================================================================
# 12. MERCHANT-LEVEL SUMMARY
# =============================================================================

"""
Purpose:
    Summarize merchant-level transaction performance.

Metrics:
    - total transactions,
    - total processed amount,
    - success count,
    - failed count,
    - pending count,
    - failure rate.

Use:
    Merchant-level analysis can identify merchants with elevated transaction
    problems and support merchant operations or integration-quality reviews.
"""

fact_with_merchant = fact_transactions.merge(
    dim_merchant,
    on="merchant_key",
    how="left",
)

merchant_summary = (
    fact_with_merchant
    .groupby(["merchant_id", "merchant_name"], as_index=False)
    .agg(
        total_transactions=("transaction_id", "count"),
        total_amount=("product_amount", "sum"),
        success_count=("is_success", "sum"),
        failed_count=("is_failed", "sum"),
        pending_count=("is_pending", "sum"),
    )
)

merchant_summary["failure_rate"] = (
    merchant_summary["failed_count"] / merchant_summary["total_transactions"]
)

merchant_summary = merchant_summary.sort_values(
    ["total_amount", "failure_rate"],
    ascending=[False, False],
).reset_index(drop=True)

print("\nMerchant summary preview:")
print(merchant_summary.head(20).round(4))


# =============================================================================
# 13. OPTIONAL DEVICE AND LOCATION SEGMENTATION
# =============================================================================

"""
Purpose:
    Extend the analysis to access context.

Device Segmentation:
    Compare success and failure rates by device_type.

Location Segmentation:
    Compare success and failure rates by location.

Note:
    Because device_type is not included in the current star schema as a separate
    dimension, this section can be calculated from the feature-engineered df.
    If device-level analysis is central to the final paper, create dim_device and
    include device_key in the fact table.
"""

device_summary = (
    df.groupby("device_type", as_index=False)
    .agg(
        total_transactions=("transaction_id", "count"),
        success_count=("is_success", "sum"),
        failed_count=("is_failed", "sum"),
        pending_count=("is_pending", "sum"),
        total_amount=("product_amount", "sum"),
    )
)

device_summary["failure_rate"] = (
    device_summary["failed_count"] / device_summary["total_transactions"]
)

location_summary = (
    df.groupby("location", as_index=False)
    .agg(
        total_transactions=("transaction_id", "count"),
        success_count=("is_success", "sum"),
        failed_count=("is_failed", "sum"),
        pending_count=("is_pending", "sum"),
        total_amount=("product_amount", "sum"),
    )
)

location_summary["failure_rate"] = (
    location_summary["failed_count"] / location_summary["total_transactions"]
)

print("\nDevice summary:")
print(device_summary.round(4))

print("\nLocation summary:")
print(location_summary.round(4))


# =============================================================================
# 14. CREATE JOURNAL-READY SUMMARY TABLES
# =============================================================================

"""
Purpose:
    Prepare compact tables that can be inserted into the manuscript.

Recommended Manuscript Tables:
    Table 1:
        Dataset variables and analytical role.
    Table 2:
        Methodological pipeline.
    Table 3:
        Overall transaction performance.
    Table 4:
        Payment-method risk and leakage.
    Table 5:
        High-risk product categories.

This section creates tables 3, 4, and 5 directly from the processed data.
Tables 1 and 2 are usually written manually because they describe methodology.
"""

journal_table_overall = overall_kpi.copy()

journal_table_payment = payment_summary[
    [
        "payment_method",
        "total_transactions",
        "total_amount",
        "success_count",
        "failed_count",
        "failed_amount",
        "success_rate",
        "failure_rate",
    ]
].copy()

journal_table_category = category_summary[
    [
        "product_category",
        "total_transactions",
        "success_count",
        "failed_count",
        "pending_count",
        "success_rate",
        "failure_rate",
        "high_risk_flag",
    ]
].copy()

journal_table_high_risk_category = high_risk_categories[
    [
        "product_category",
        "total_transactions",
        "success_count",
        "failed_count",
        "failure_rate",
    ]
].copy()


# =============================================================================
# 15. EXPORT PROCESSED TABLES
# =============================================================================

"""
Purpose:
    Save all analytical outputs so that the research is reproducible.

Exports:
    Cleaned data:
        cleaned_digital_wallet_transactions.csv

    Star schema:
        fact_transactions.csv
        dim_date.csv
        dim_user.csv
        dim_merchant.csv
        dim_payment.csv
        dim_category.csv
        dim_location.csv

    KPI tables:
        overall_kpi.csv
        monthly_kpi.csv
        payment_summary.csv
        category_summary.csv
        high_risk_categories.csv
        merchant_summary.csv
        device_summary.csv
        location_summary.csv

Journal Reproducibility:
    These outputs can be cited in the paper as processed analytical artifacts.
"""

df.to_csv(OUTPUT_DIR / "cleaned_digital_wallet_transactions.csv", index=False)

fact_transactions.to_csv(OUTPUT_DIR / "fact_transactions.csv", index=False)
dim_date.to_csv(OUTPUT_DIR / "dim_date.csv", index=False)
dim_user.to_csv(OUTPUT_DIR / "dim_user.csv", index=False)
dim_merchant.to_csv(OUTPUT_DIR / "dim_merchant.csv", index=False)
dim_payment.to_csv(OUTPUT_DIR / "dim_payment.csv", index=False)
dim_category.to_csv(OUTPUT_DIR / "dim_category.csv", index=False)
dim_location.to_csv(OUTPUT_DIR / "dim_location.csv", index=False)

overall_kpi.to_csv(OUTPUT_DIR / "overall_kpi.csv", index=False)
monthly_kpi.to_csv(OUTPUT_DIR / "monthly_kpi.csv", index=False)
payment_summary.to_csv(OUTPUT_DIR / "payment_summary.csv", index=False)
category_summary.to_csv(OUTPUT_DIR / "category_summary.csv", index=False)
high_risk_categories.to_csv(OUTPUT_DIR / "high_risk_categories.csv", index=False)
merchant_summary.to_csv(OUTPUT_DIR / "merchant_summary.csv", index=False)
device_summary.to_csv(OUTPUT_DIR / "device_summary.csv", index=False)
location_summary.to_csv(OUTPUT_DIR / "location_summary.csv", index=False)

journal_table_overall.to_csv(OUTPUT_DIR / "journal_table_overall.csv", index=False)
journal_table_payment.to_csv(OUTPUT_DIR / "journal_table_payment.csv", index=False)
journal_table_category.to_csv(OUTPUT_DIR / "journal_table_category.csv", index=False)
journal_table_high_risk_category.to_csv(
    OUTPUT_DIR / "journal_table_high_risk_category.csv",
    index=False,
)

print("\nAll output files saved to:", OUTPUT_DIR.resolve())


# =============================================================================
# 16. OPTIONAL VALIDATION CHECKS
# =============================================================================

"""
Purpose:
    Ensure the analytical pipeline did not introduce data loss or inconsistent joins.

Validation Rules:
    1. Number of rows in fact table should equal number of rows in cleaned dataset.
    2. No missing foreign keys should exist in the fact table.
    3. Total transactions should match fact table row count.
    4. Sum of success, failed, and pending flags should equal total transactions,
       assuming transaction_status has only these three categories.
    5. Successful volume plus failed amount plus pending amount should equal total
       product amount, assuming every transaction belongs to one of the three statuses.
"""

assert fact_transactions.shape[0] == df.shape[0], (
    "Fact table row count does not match cleaned data row count."
)

foreign_key_columns = [
    "date_key",
    "user_key",
    "merchant_key",
    "payment_method_key",
    "category_key",
    "location_key",
]

missing_foreign_keys = fact_transactions[foreign_key_columns].isna().sum().sum()
assert missing_foreign_keys == 0, "Missing foreign keys found in fact table."

status_flag_sum = (
    fact_transactions["is_success"].sum()
    + fact_transactions["is_failed"].sum()
    + fact_transactions["is_pending"].sum()
)

assert status_flag_sum == fact_transactions.shape[0], (
    "Transaction status flags do not sum to total transactions."
)

total_amount_from_statuses = successful_volume + failed_amount + pending_amount
total_amount_direct = fact_transactions["product_amount"].sum()

assert np.isclose(total_amount_from_statuses, total_amount_direct), (
    "Status-level amount total does not equal direct total product amount."
)

print("\nValidation checks passed successfully.")


# =============================================================================
# 17. JOURNAL METHOD DESCRIPTION TEMPLATE
# =============================================================================

"""
The following text can be adapted into the Methodology section of the manuscript:

    The raw transaction-level dataset was imported using Python and pandas. Initial
    profiling was performed to inspect data types, missing values, duplicate
    transaction identifiers, numeric distributions, and categorical frequency
    distributions. The artificial index column was removed, transaction dates were
    converted into datetime format, and monetary fields were enforced as numeric
    variables. No observations were removed after cleaning because all records
    contained valid critical identifiers and positive transaction amounts.

    Feature engineering was performed to construct temporal, outcome, and fee-based
    variables. Date-derived features included date, year, month, day of week, hour,
    and month-year. Transaction outcome flags were created for successful, failed,
    and pending transactions. A fee-rate percentage variable was computed as the
    transaction fee divided by the product amount.

    To support scalable analytical reporting, the cleaned dataset was converted into
    a star schema consisting of one fact table and six dimensions: date, user,
    merchant, payment method, product category, and location. The fact table retained
    one row per transaction and stored foreign keys to the dimensions along with
    monetary measures and transaction outcome flags.

    Transaction performance was measured using success rate, failure rate, pending
    rate, successful transaction volume, and failed transaction amount. Failed
    transaction amount was interpreted as potential revenue leakage. Monthly
    performance was evaluated by aggregating transactions by year and month and
    calculating month-over-month growth in successful transaction volume. Segment
    risk was evaluated by grouping transactions by payment method and product
    category. Product categories were flagged as high-risk when their failure rate
    exceeded 1.5 times the average category failure rate.
"""


# =============================================================================
# END OF PSEUDOCODE
# =============================================================================
'''

path = Path("/mnt/data/digital_wallet_journal_pseudocode.py")
path.write_text(code, encoding="utf-8")
print(f"Created: {path}")
print(f"File size: {path.stat().st_size:,} bytes")