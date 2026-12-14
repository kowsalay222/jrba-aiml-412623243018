


import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def load_raw(path):
    """Load the CSV while keeping every value as text."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean_customers(raw):
    """Return a cleaned copy of the customer DataFrame."""

    # Work on a copy so the original DataFrame is unchanged.
    df = raw.copy()

    # R1: Remove spaces at the beginning and end of every value.
    df = df.apply(lambda column: column.str.strip())

    # R2: Convert plan and area_type to Title case.
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: Remove Rs and commas, then convert monthly_fee to integers.
    df["monthly_fee"] = (
        df["monthly_fee"]
        .str.replace(r"(?i)rs\s*", "", regex=True)
        .str.replace(",", "", regex=False)
    )
    df["monthly_fee"] = pd.to_numeric(
        df["monthly_fee"], errors="coerce"
    ).astype(int)

    # R4: Convert Yes/No to 1/0 and remove unknown churn values.
    df["churned"] = df["churned"].str.lower()
    df = df[df["churned"].isin(["yes", "no"])].copy()
    df["churned"] = df["churned"].map({"yes": 1, "no": 0})

    # R5: Remove duplicate customer IDs, keeping the first occurrence.
    df = df.drop_duplicates(subset="customer_id", keep="first")

    # R6: Keep only valid tenure values of at least 1 month.
    df["tenure_months"] = pd.to_numeric(
        df["tenure_months"], errors="coerce"
    )
    df = df[
        df["tenure_months"].notna()
        & (df["tenure_months"] >= 1)
    ].copy()
    df["tenure_months"] = df["tenure_months"].astype(int)

    # R7: Convert average speed to numeric; missing values remain NaN.
    df["avg_speed_mbps"] = pd.to_numeric(
        df["avg_speed_mbps"], errors="coerce"
    )

    # R8: Convert the three count columns to integers.
    integer_columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m"
    ]

    for column in integer_columns:
        df[column] = pd.to_numeric(df[column], errors="raise").astype(int)

    # Preserve the original column order and reset the index.
    return df[raw.columns].reset_index(drop=True)


def churn_rate_by(df, column):
    """Calculate churn percentage for each value of a column."""
    return (
        df.groupby(column)["churned"]
        .mean()
        .mul(100)
        .round(1)
        .sort_index()
    )


def main(argv=None):
    """Clean customer data, print results and create the EDA chart."""

    if argv is None:
        argv = sys.argv[1:]

    # Use the provided path or the default customer CSV path.
    input_path = argv[0] if argv else "data/customers.csv"

    # Load and clean the data.
    raw = load_raw(input_path)
    clean = clean_customers(raw)

    # Create the output folder.
    output_dir = Path("out")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save the cleaned customer data.
    clean.to_csv(output_dir / "customers_clean.csv", index=False)

    # Print exactly the four required result lines.
    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(f"Missing avg_speed_mbps: {clean['avg_speed_mbps'].isna().sum()}")

    # Calculate churn rates for both charts.
    payment_rates = churn_rate_by(clean, "payment_mode")
    support_rates = churn_rate_by(clean, "support_calls_last_3m")

    # Create two bar charts side by side.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    payment_rates.plot(
        kind="bar",
        ax=axes[0],
        title="Churn Rate by Payment Mode",
        ylabel="Churn Rate (%)",
        xlabel="Payment Mode"
    )

    support_rates.plot(
        kind="bar",
        ax=axes[1],
        title="Churn Rate by Support Calls",
        ylabel="Churn Rate (%)",
        xlabel="Support Calls (Last 3 Months)"
    )

    fig.tight_layout()
    fig.savefig(output_dir / "eda.png", dpi=150)
    plt.close(fig)

    return 0


if __name__ == "__main__":
    sys.exit(main())
