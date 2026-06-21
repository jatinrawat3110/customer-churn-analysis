# Customer Churn Analysis

End-to-end customer churn analytics project using Python.  
Analyze churn patterns, export summary reports, generate charts, and train a prediction model.

---

## Project Structure

```
Customer Churn Analysis/
│
├── README.md                          # Project overview & setup (this file)
│
├── data/
│   └── customer_churn.csv             # Main dataset (15,000 customer records)
│
├── scripts/
│   ├── churn_analysis.py              # EDA, summaries, charts, terminal insights
│   └── churn_model.py                 # Logistic regression churn prediction model
│
└── dashboards/
    └── exports/                       # Auto-generated outputs (run scripts first)
        │
        ├── CSV Summaries
        │   ├── churn_overall.csv
        │   ├── churn_by_contract_type.csv
        │   ├── churn_by_payment_method.csv
        │   ├── churn_by_customer_segment.csv
        │   ├── churn_by_region.csv
        │   ├── tenure_stats.csv
        │   ├── monthly_charge_stats.csv
        │   ├── churn_by_support_tickets_bucket.csv
        │   └── churn_by_tenure_range.csv
        │
        └── Charts (PNG)
            ├── churn_by_contract_type.png
            ├── churn_by_tenure_range.png
            ├── churn_by_payment_method.png
            └── churn_vs_support_tickets.png
```

---

## Dataset

**File:** `data/customer_churn.csv`  
**Records:** 15,000 customers  
**Churn rate:** ~40%

| Column | Description |
|--------|-------------|
| `customer_id` | Unique customer identifier |
| `tenure_months` | How long the customer has been active |
| `monthly_charges` | Monthly billing amount |
| `total_charges` | Lifetime charges paid |
| `contract_type` | Month-to-Month / One Year / Two Year |
| `payment_method` | Credit Card, Bank Transfer, Electronic Check, Mailed Check |
| `customer_segment` | Basic, Standard, Premium, Enterprise |
| `region` | North, South, East, West, Central |
| `support_tickets` | Number of support tickets raised |
| `churn` | Yes / No |

---

## Scripts

### 1. `scripts/churn_analysis.py`

Main analysis pipeline. It:

1. Loads `data/customer_churn.csv`
2. Cleans and validates data
3. Calculates:
   - Overall churn rate
   - Churn by contract type, payment method, segment, region
   - Average tenure (churned vs retained)
   - Average monthly charges (churned vs retained)
   - Churn by support ticket buckets
4. Prints business insights in the terminal
5. Saves summary CSVs to `dashboards/exports/`
6. Generates and saves 4 charts to `dashboards/exports/`

### 2. `scripts/churn_model.py`

Machine learning pipeline. It:

1. Loads and preprocesses the dataset
2. Trains a Logistic Regression model
3. Prints confusion matrix, classification report, and feature importance

---

## Setup

### Requirements

- Python 3.8+
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

### Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## How to Run

Run from the project root folder:

```bash
cd "Customer Churn Analysis"
```

### Step 1 — Run analysis (EDA + charts + exports)

```bash
python3 scripts/churn_analysis.py
```

**Output locations:**
- CSV summaries → `dashboards/exports/*.csv`
- Charts → `dashboards/exports/*.png`
- Insights → printed in terminal

### Step 2 — Run ML model (optional)

```bash
python3 scripts/churn_model.py
```

**Output:** model metrics and feature importance printed in terminal

---

## Key Business Insights

| Driver | Finding |
|--------|---------|
| Contract type | Month-to-month customers churn the most |
| Support tickets | More tickets = higher churn risk |
| Payment method | Mailed check users show higher churn |
| Tenure | Newer customers are more likely to leave |
| Pricing | Higher monthly charges slightly increase churn |

---

## Workflow

```
customer_churn.csv
        │
        ▼
churn_analysis.py  ──►  dashboards/exports/  (CSVs + PNG charts)
        │
        ▼
   Terminal insights
        │
        ▼
churn_model.py     ──►  Model metrics + feature importance
```

---

## Tech Stack

- **Python** — core language
- **Pandas & NumPy** — data processing
- **Matplotlib & Seaborn** — visualizations
- **Scikit-learn** — machine learning

---

## Future Improvements

- Add Random Forest / XGBoost models
- Build a Power BI or Streamlit dashboard
- Deploy real-time churn scoring API
