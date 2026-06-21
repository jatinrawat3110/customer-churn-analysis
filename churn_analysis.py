import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix


# ---------------- Paths & Setup ----------------

def get_paths():
    """
    Resolve project-relative paths so the script works wherever you run it.
    Ensures dashboards/exports folder exists.
    """
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "customer_churn.csv"
    export_dir = project_root / "dashboards" / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    print(f"Charts and summary CSVs will be saved to: {export_dir}")
    return data_path, export_dir


# ---------------- Data Cleaning & Summary ----------------

def load_and_clean_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Data file not found at {csv_path}")

    df = pd.read_csv(csv_path)

    required_columns = {
        "customer_id", "tenure_months", "monthly_charges", "total_charges",
        "contract_type", "payment_method", "customer_segment", "region",
        "support_tickets", "churn"
    }
    missing_cols = required_columns.difference(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Normalize churn values
    df["churn"] = df["churn"].astype(str).str.strip().str.upper().map({"YES": "Yes", "NO": "No"})
    if df["churn"].isna().any():
        raise ValueError("Found invalid churn values after normalization.")

    # Numeric conversion
    numeric_cols = ["tenure_months", "monthly_charges", "total_charges", "support_tickets"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=numeric_cols)

    # Reasonable ranges
    df = df[df["tenure_months"].between(0, 120)]
    df = df[df["monthly_charges"].between(0, 1_000)]
    df = df[df["total_charges"].between(0, 100_000)]
    df = df[df["support_tickets"].between(0, 100)]

    df["churn_flag"] = np.where(df["churn"] == "Yes", 1, 0)
    return df


def compute_summaries(df: pd.DataFrame) -> dict:
    summaries = {}
    summaries["overall_churn_rate"] = df["churn_flag"].mean()

    def churn_by(col):
        grouped = df.groupby(col)["churn_flag"].agg(churn_rate="mean", customers="count").reset_index()
        grouped["churn_rate"] = grouped["churn_rate"].round(4)
        return grouped.sort_values("churn_rate", ascending=False)

    summaries["churn_by_contract_type"] = churn_by("contract_type")
    summaries["churn_by_payment_method"] = churn_by("payment_method")
    summaries["churn_by_customer_segment"] = churn_by("customer_segment")
    summaries["churn_by_region"] = churn_by("region")

    summaries["tenure_stats"] = df.groupby("churn")["tenure_months"].agg(
        avg_tenure_months="mean", median_tenure_months="median", customers="count"
    ).round(2).reset_index()

    summaries["monthly_charge_stats"] = df.groupby("churn")["monthly_charges"].agg(
        avg_monthly_charges="mean", median_monthly_charges="median", customers="count"
    ).round(2).reset_index()

    # Support tickets bucket
    ticket_bins = [-0.1, 0, 2, 5, 8, np.inf]
    ticket_labels = ["0", "1-2", "3-5", "6-8", "9+"]
    df["support_tickets_bucket"] = pd.cut(df["support_tickets"], bins=ticket_bins, labels=ticket_labels)
    summaries["churn_by_support_tickets_bucket"] = df.groupby("support_tickets_bucket")["churn_flag"].agg(
        churn_rate="mean", customers="count"
    ).reset_index().assign(churn_rate=lambda x: x["churn_rate"].round(4))

    # Tenure range
    tenure_bins = [0, 6, 12, 24, 36, 48, 72, np.inf]
    tenure_labels = ["0-6", "7-12", "13-24", "25-36", "37-48", "49-72", "73+"]
    df["tenure_range"] = pd.cut(df["tenure_months"], bins=tenure_bins, labels=tenure_labels)
    summaries["churn_by_tenure_range"] = df.groupby("tenure_range")["churn_flag"].agg(
        churn_rate="mean", customers="count"
    ).reset_index().assign(churn_rate=lambda x: x["churn_rate"].round(4))

    summaries["data"] = df
    return summaries


def save_summaries(summaries: dict, export_dir: Path) -> None:
    (export_dir / "churn_overall.csv").write_text(
        f"metric,value\nchurn_rate,{summaries['overall_churn_rate']:.4f}\n", encoding="utf-8"
    )
    for key, filename in [
        ("churn_by_contract_type", "churn_by_contract_type.csv"),
        ("churn_by_payment_method", "churn_by_payment_method.csv"),
        ("churn_by_customer_segment", "churn_by_customer_segment.csv"),
        ("churn_by_region", "churn_by_region.csv"),
        ("tenure_stats", "tenure_stats.csv"),
        ("monthly_charge_stats", "monthly_charge_stats.csv"),
        ("churn_by_support_tickets_bucket", "churn_by_support_tickets_bucket.csv"),
        ("churn_by_tenure_range", "churn_by_tenure_range.csv"),
    ]:
        summaries[key].to_csv(export_dir / filename, index=False)


# ---------------- Plotting ----------------

def configure_plot_style():
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "figure.figsize": (10, 6),
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    })


def plot_and_save_charts(summaries: dict, export_dir: Path) -> None:
    configure_plot_style()
    df = summaries["data"]

    # Churn by contract type
    fig, ax = plt.subplots()
    sns.barplot(data=summaries["churn_by_contract_type"], x="contract_type", y="churn_rate", ax=ax, palette="viridis")
    ax.set_title("Churn Rate by Contract Type")
    ax.set_ylabel("Churn Rate"); ax.set_xlabel("Contract Type")
    ax.set_ylim(0,1); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y,_: f"{y:.0%}"))
    plt.tight_layout(); fig.savefig(export_dir / "churn_by_contract_type.png"); plt.close(fig)

    # Churn by tenure range
    fig, ax = plt.subplots()
    sns.barplot(data=summaries["churn_by_tenure_range"], x="tenure_range", y="churn_rate", ax=ax, palette="magma")
    ax.set_title("Churn Rate by Tenure Range")
    ax.set_ylabel("Churn Rate"); ax.set_xlabel("Tenure Range")
    ax.set_ylim(0,1); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y,_: f"{y:.0%}"))
    plt.tight_layout(); fig.savefig(export_dir / "churn_by_tenure_range.png"); plt.close(fig)

    # Churn by payment method
    fig, ax = plt.subplots()
    sns.barplot(data=summaries["churn_by_payment_method"], x="payment_method", y="churn_rate", ax=ax, palette="cubehelix")
    ax.set_title("Churn Rate by Payment Method")
    ax.set_ylabel("Churn Rate"); ax.set_xlabel("Payment Method")
    ax.set_ylim(0,1); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y,_: f"{y:.0%}"))
    plt.tight_layout(); fig.savefig(export_dir / "churn_by_payment_method.png"); plt.close(fig)

    # Churn vs support tickets
    fig, ax = plt.subplots()
    ticket_summary = df.groupby("support_tickets")["churn_flag"].mean().reset_index().rename(columns={"churn_flag":"churn_rate"})
    sns.lineplot(data=ticket_summary, x="support_tickets", y="churn_rate", marker="o", ax=ax)
    ax.set_title("Churn Rate vs Support Tickets")
    ax.set_ylabel("Churn Rate"); ax.set_xlabel("Support Tickets")
    ax.set_ylim(0,1); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y,_: f"{y:.0%}"))
    plt.tight_layout(); fig.savefig(export_dir / "churn_vs_support_tickets.png"); plt.close(fig)


# ---------------- Business Insights ----------------

def print_business_insights(summaries: dict):
    overall_rate = summaries["overall_churn_rate"]
    def pct(x): return f"{x*100:.1f}%"
    print("\n"+"="*80)
    print("CUSTOMER CHURN ANALYSIS SUMMARY")
    print("="*80+"\n")
    print(f"Overall churn rate: {pct(overall_rate)}\n")
    for key, name in [
        ("churn_by_contract_type", "Contract Type"),
        ("churn_by_payment_method", "Payment Method"),
        ("churn_by_customer_segment", "Customer Segment"),
        ("churn_by_region", "Region"),
        ("churn_by_support_tickets_bucket", "Support Tickets Bucket")
    ]:
        df = summaries[key]
        print(f"Churn by {name}:")
        for _, row in df.iterrows():
            val = row.get("contract_type") or row.get("payment_method") or row.get("customer_segment") or row.get("region") or row.get("support_tickets_bucket")
            print(f"  - {val}: {pct(row['churn_rate'])} churn across {row['customers']} customers")
        print()


# ---------------- Model Feature Importance ----------------

def train_churn_model(df: pd.DataFrame):
    df_model = df.copy()
    df_model["churn"] = df_model["churn"].map({"Yes":1,"No":0})
    cat_cols = ["contract_type", "payment_method", "customer_segment", "region"]
    for col in cat_cols: df_model[col] = LabelEncoder().fit_transform(df_model[col])
    X = df_model.drop(["customer_id","churn"],axis=1)
    y = df_model["churn"]
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train,y_train)
    preds = model.predict(X_test)
    print("\nConfusion Matrix:\n", confusion_matrix(y_test,preds))
    print("\nClassification Report:\n", classification_report(y_test,preds))
    importance = pd.DataFrame({"feature":X.columns,"impact":model.coef_[0]}).sort_values("impact",ascending=False)
    print("\nFeature impact on churn:\n", importance)
    return model


# ---------------- Main ----------------

def main():
    data_path, export_dir = get_paths()
    df = load_and_clean_data(data_path)
    summaries = compute_summaries(df)
    save_summaries(summaries, export_dir)
    plot_and_save_charts(summaries, export_dir)
    print_business_insights(summaries)
    train_churn_model(df)


if __name__=="__main__":
    main()
