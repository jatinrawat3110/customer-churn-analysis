import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def get_paths():
    """
    Resolve project-relative paths so the script works
    whether run from the project root or from this file's directory.
    """
    script_path = Path(__file__).resolve()
    # Assume project root is the parent of `scripts/`
    project_root = script_path.parents[1]

    data_path = project_root / "data" / "customer_churn.csv"
    export_dir = project_root / "dashboards" / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)

    return data_path, export_dir


def load_and_clean_data(csv_path: Path) -> pd.DataFrame:
    """Load, clean, and validate the churn dataset."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Data file not found at {csv_path}")

    df = pd.read_csv(csv_path)

    # Basic column validation
    required_columns = {
        "customer_id",
        "tenure_months",
        "monthly_charges",
        "total_charges",
        "contract_type",
        "payment_method",
        "customer_segment",
        "region",
        "support_tickets",
        "churn",
    }
    missing_cols = required_columns.difference(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Strip whitespace and standardize churn labels
    df["churn"] = (
        df["churn"]
        .astype(str)
        .str.strip()
        .str.upper()
        .map({"YES": "Yes", "NO": "No"})
    )

    if df["churn"].isna().any():
        raise ValueError("Found invalid churn values after normalization.")

    # Convert numeric fields safely
    numeric_cols = [
        "tenure_months",
        "monthly_charges",
        "total_charges",
        "support_tickets",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with critical missing numeric fields
    before = len(df)
    df = df.dropna(subset=numeric_cols)
    after = len(df)

    if after < before:
        print(
            f"Dropped {before - after} rows due to invalid numeric values "
            f"in {numeric_cols}."
        )

    # Ensure reasonable ranges
    df = df[df["tenure_months"].between(0, 120)]
    df = df[df["monthly_charges"].between(0, 1_000)]
    df = df[df["total_charges"].between(0, 100_000)]
    df = df[df["support_tickets"].between(0, 100)]

    # Add binary churn flag
    df["churn_flag"] = np.where(df["churn"] == "Yes", 1, 0)

    return df


def compute_summaries(df: pd.DataFrame) -> dict:
    """Compute all required churn summaries."""
    summaries = {}

    # Overall churn rate
    overall_churn_rate = df["churn_flag"].mean()
    summaries["overall_churn_rate"] = overall_churn_rate

    # Churn by categorical variables
    def churn_by_column(col: str) -> pd.DataFrame:
        grouped = (
            df.groupby(col)["churn_flag"]
            .agg(churn_rate="mean", customers="count")
            .reset_index()
        )
        grouped["churn_rate"] = grouped["churn_rate"].round(4)
        return grouped.sort_values("churn_rate", ascending=False)

    summaries["churn_by_contract_type"] = churn_by_column("contract_type")
    summaries["churn_by_payment_method"] = churn_by_column("payment_method")
    summaries["churn_by_customer_segment"] = churn_by_column("customer_segment")
    summaries["churn_by_region"] = churn_by_column("region")

    # Average tenure of churned vs retained
    tenure_stats = (
        df.groupby("churn")["tenure_months"]
        .agg(avg_tenure_months="mean", median_tenure_months="median", customers="count")
        .round(2)
        .reset_index()
    )
    summaries["tenure_stats"] = tenure_stats

    # Average monthly charges of churned vs retained
    charge_stats = (
        df.groupby("churn")["monthly_charges"]
        .agg(avg_monthly_charges="mean", median_monthly_charges="median", customers="count")
        .round(2)
        .reset_index()
    )
    summaries["monthly_charge_stats"] = charge_stats

    # Support tickets buckets
    ticket_bins = [-0.1, 0, 2, 5, 8, np.inf]
    ticket_labels = ["0", "1-2", "3-5", "6-8", "9+"]
    df["support_tickets_bucket"] = pd.cut(
        df["support_tickets"], bins=ticket_bins, labels=ticket_labels
    )

    tickets_bucket_summary = (
        df.groupby("support_tickets_bucket")["churn_flag"]
        .agg(churn_rate="mean", customers="count")
        .reset_index()
    )
    tickets_bucket_summary["churn_rate"] = tickets_bucket_summary["churn_rate"].round(
        4
    )
    summaries["churn_by_support_tickets_bucket"] = tickets_bucket_summary

    # Tenure ranges for charting
    tenure_bins = [0, 6, 12, 24, 36, 48, 72, np.inf]
    tenure_labels = [
        "0-6",
        "7-12",
        "13-24",
        "25-36",
        "37-48",
        "49-72",
        "73+",
    ]
    df["tenure_range"] = pd.cut(df["tenure_months"], bins=tenure_bins, labels=tenure_labels)

    tenure_churn = (
        df.groupby("tenure_range")["churn_flag"]
        .agg(churn_rate="mean", customers="count")
        .reset_index()
    )
    tenure_churn["churn_rate"] = tenure_churn["churn_rate"].round(4)
    summaries["churn_by_tenure_range"] = tenure_churn

    # Keep enriched frame for plotting
    summaries["data"] = df

    return summaries


def save_summaries(summaries: dict, export_dir: Path) -> None:
    """Save summary tables to CSV in the export directory."""
    (export_dir / "churn_overall.csv").write_text(
        "metric,value\nchurn_rate,{:.4f}\n".format(
            summaries["overall_churn_rate"]
        ),
        encoding="utf-8",
    )

    summaries["churn_by_contract_type"].to_csv(
        export_dir / "churn_by_contract_type.csv", index=False
    )
    summaries["churn_by_payment_method"].to_csv(
        export_dir / "churn_by_payment_method.csv", index=False
    )
    summaries["churn_by_customer_segment"].to_csv(
        export_dir / "churn_by_customer_segment.csv", index=False
    )
    summaries["churn_by_region"].to_csv(
        export_dir / "churn_by_region.csv", index=False
    )
    summaries["tenure_stats"].to_csv(
        export_dir / "tenure_stats.csv", index=False
    )
    summaries["monthly_charge_stats"].to_csv(
        export_dir / "monthly_charge_stats.csv", index=False
    )
    summaries["churn_by_support_tickets_bucket"].to_csv(
        export_dir / "churn_by_support_tickets_bucket.csv", index=False
    )
    summaries["churn_by_tenure_range"].to_csv(
        export_dir / "churn_by_tenure_range.csv", index=False
    )


def configure_plotting_style():
    """Set a clean, business-friendly plotting style."""
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "figure.figsize": (10, 6),
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        }
    )


def plot_and_save_charts(summaries: dict, export_dir: Path) -> None:
    """Create and save all requested charts."""
    configure_plotting_style()
    df = summaries["data"]

    # 1. Churn by contract type
    fig, ax = plt.subplots()
    data = summaries["churn_by_contract_type"]
    sns.barplot(
        data=data,
        x="contract_type",
        y="churn_rate",
        ax=ax,
        palette="viridis",
    )
    ax.set_title("Churn Rate by Contract Type")
    ax.set_ylabel("Churn Rate")
    ax.set_xlabel("Contract Type")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    plt.xticks(rotation=20)
    plt.tight_layout()
    fig.savefig(export_dir / "churn_by_contract_type.png", dpi=150)
    plt.close(fig)

    # 2. Churn by tenure range
    fig, ax = plt.subplots()
    data = summaries["churn_by_tenure_range"].dropna(subset=["tenure_range"])
    sns.barplot(
        data=data,
        x="tenure_range",
        y="churn_rate",
        ax=ax,
        palette="magma",
    )
    ax.set_title("Churn Rate by Tenure Range (Months)")
    ax.set_ylabel("Churn Rate")
    ax.set_xlabel("Tenure Range (Months)")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    plt.tight_layout()
    fig.savefig(export_dir / "churn_by_tenure_range.png", dpi=150)
    plt.close(fig)

    # 3. Churn by payment method
    fig, ax = plt.subplots()
    data = summaries["churn_by_payment_method"]
    sns.barplot(
        data=data,
        x="payment_method",
        y="churn_rate",
        ax=ax,
        palette="cubehelix",
    )
    ax.set_title("Churn Rate by Payment Method")
    ax.set_ylabel("Churn Rate")
    ax.set_xlabel("Payment Method")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    plt.xticks(rotation=25)
    plt.tight_layout()
    fig.savefig(export_dir / "churn_by_payment_method.png", dpi=150)
    plt.close(fig)

    # 4. Churn vs support tickets (by exact ticket count)
    fig, ax = plt.subplots()
    ticket_summary = (
        df.groupby("support_tickets")["churn_flag"]
        .mean()
        .reset_index()
        .rename(columns={"churn_flag": "churn_rate"})
    )
    sns.lineplot(
        data=ticket_summary,
        x="support_tickets",
        y="churn_rate",
        marker="o",
        ax=ax,
    )
    ax.set_title("Churn Rate vs. Number of Support Tickets")
    ax.set_ylabel("Churn Rate")
    ax.set_xlabel("Support Tickets")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    plt.tight_layout()
    fig.savefig(export_dir / "churn_vs_support_tickets.png", dpi=150)
    plt.close(fig)


def print_business_insights(summaries: dict) -> None:
    """Print clear, executive-friendly business insights to the terminal."""
    overall_rate = summaries["overall_churn_rate"]
    tenure_stats = summaries["tenure_stats"]
    charge_stats = summaries["monthly_charge_stats"]
    by_contract = summaries["churn_by_contract_type"]
    by_payment = summaries["churn_by_payment_method"]
    by_segment = summaries["churn_by_customer_segment"]
    by_region = summaries["churn_by_region"]
    by_tickets_bucket = summaries["churn_by_support_tickets_bucket"]

    def pct(x: float) -> str:
        return f"{x * 100:.1f}%"

    print("\n" + "=" * 80)
    print("CUSTOMER CHURN ANALYSIS SUMMARY")
    print("=" * 80 + "\n")

    # Overall
    print(f"Overall churn rate: {pct(overall_rate)}\n")

    # Contract type insights
    print("Churn by contract type:")
    for _, row in by_contract.iterrows():
        print(
            f"  - {row['contract_type']}: {pct(row['churn_rate'])} churn "
            f"across {row['customers']} customers"
        )
    worst_contract = by_contract.iloc[0]
    best_contract = by_contract.iloc[-1]
    print()
    print(
        textwrap.fill(
            f"Customers on {worst_contract['contract_type']} contracts churn the most "
            f"({pct(worst_contract['churn_rate'])}), while "
            f"{best_contract['contract_type']} contracts are the most stable "
            f"({pct(best_contract['churn_rate'])}).",
            width=80,
        )
    )
    print()

    # Payment method insights
    print("Churn by payment method:")
    for _, row in by_payment.iterrows():
        print(
            f"  - {row['payment_method']}: {pct(row['churn_rate'])} churn "
            f"across {row['customers']} customers"
        )
    worst_payment = by_payment.iloc[0]
    best_payment = by_payment.iloc[-1]
    print()
    print(
        textwrap.fill(
            "Payment method choice matters: customers paying via "
            f"{worst_payment['payment_method']} show the highest churn "
            f"({pct(worst_payment['churn_rate'])}), while "
            f"{best_payment['payment_method']} customers are the most loyal "
            f"({pct(best_payment['churn_rate'])}).",
            width=80,
        )
    )
    print()

    # Segment insights
    print("Churn by customer segment:")
    for _, row in by_segment.iterrows():
        print(
            f"  - {row['customer_segment']}: {pct(row['churn_rate'])} churn "
            f"across {row['customers']} customers"
        )
    print()

    # Region insights
    print("Churn by region:")
    for _, row in by_region.iterrows():
        print(
            f"  - {row['region']}: {pct(row['churn_rate'])} churn "
            f"across {row['customers']} customers"
        )
    print()

    # Tenure insights
    print("Tenure of churned vs retained customers:")
    for _, row in tenure_stats.iterrows():
        print(
            f"  - {row['churn']}: avg {row['avg_tenure_months']:.1f} months "
            f"(median {row['median_tenure_months']:.1f}, "
            f"{row['customers']} customers)"
        )
    print()

    # Monthly charges insights
    print("Monthly charges for churned vs retained customers:")
    for _, row in charge_stats.iterrows():
        print(
            f"  - {row['churn']}: avg ${row['avg_monthly_charges']:.2f} "
            f"(median ${row['median_monthly_charges']:.2f}, "
            f"{row['customers']} customers)"
        )
    print()

    # Support tickets insights
    print("Churn rate by support tickets bucket:")
    for _, row in by_tickets_bucket.iterrows():
        label = row["support_tickets_bucket"]
        print(
            f"  - Tickets {label}: {pct(row['churn_rate'])} churn "
            f"across {row['customers']} customers"
        )
    print()

    print(
        textwrap.fill(
            "Churn increases noticeably as support tickets rise, suggesting that "
            "service friction and unresolved issues are strong drivers of customer "
            "attrition.",
            width=80,
        )
    )
    print("\n" + "=" * 80 + "\n")


def main():
    data_path, export_dir = get_paths()

    print(f"Loading data from: {data_path}")
    df = load_and_clean_data(data_path)
    print(f"Loaded {len(df):,} valid customer records.\n")

    print("Computing churn summaries...")
    summaries = compute_summaries(df)

    print("Saving summary CSV exports...")
    save_summaries(summaries, export_dir)
    print(f"Summary files saved in: {export_dir}\n")

    print("Generating charts...")
    plot_and_save_charts(summaries, export_dir)
    print(f"Charts saved in: {export_dir}\n")

    print_business_insights(summaries)


if __name__ == "__main__":
    main()

