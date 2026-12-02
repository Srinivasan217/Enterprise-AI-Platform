
from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

RAW.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)

COUNTRIES = [
    "India",
    "United States",
    "United Kingdom",
    "Singapore",
    "Australia",
]

REGIONS = [
    "North",
    "South",
    "East",
    "West",
]

PRODUCTS = [
    "Laptop",
    "Mobile",
    "Tablet",
    "Monitor",
    "Accessories",
]

# -------------------------------------------------
# 1. CUSTOMERS DATASET
# -------------------------------------------------

n_customers = 2000

customer_ids = [
    f"CUST-{i:05d}" for i in range(1, n_customers + 1)
]

signup_dates = pd.to_datetime(
    rng.choice(
        pd.date_range("2021-01-01", "2025-12-31"),
        size=n_customers
    )
)

monthly_spend = rng.normal(
    loc=5000,
    scale=1800,
    size=n_customers
).clip(500, 15000).round(2)

days_inactive = rng.integers(0, 180, n_customers)

churn_probability = (
    0.08
    + (days_inactive / 180) * 0.55
    - (monthly_spend / 15000) * 0.08
)

churn_probability = np.clip(
    churn_probability, 0.03, 0.85
)

customers = pd.DataFrame({
    "customer_id": customer_ids,
    "name": [
        f"Customer {i}" for i in range(1, n_customers + 1)
    ],
    "age": rng.integers(18, 70, n_customers),
    "country": rng.choice(COUNTRIES, n_customers),
    "region": rng.choice(REGIONS, n_customers),
    "signup_date": signup_dates,
    "subscription_type": rng.choice(
        ["Basic", "Premium", "Enterprise"],
        n_customers,
        p=[0.5, 0.35, 0.15]
    ),
    "monthly_spend": monthly_spend,
    "days_inactive": days_inactive,
    "last_purchase_date": (
        pd.Timestamp("2025-12-31")
        - pd.to_timedelta(days_inactive, unit="D")
    ),
    "churn": rng.binomial(
        1, churn_probability
    ),
})

customers["monthly_spend"] = customers[
    "monthly_spend"
].round(2)

# Introduce controlled data quality issues.
customers.loc[10, "age"] = np.nan
customers.loc[20, "monthly_spend"] = np.nan
customers = pd.concat(
    [customers, customers.iloc[[0]]],
    ignore_index=True
)

customers.to_csv(
    RAW / "customers.csv",
    index=False
)

# -------------------------------------------------
# 2. EMPLOYEES DATASET
# -------------------------------------------------

n_employees = 800

employees = pd.DataFrame({
    "employee_id": [
        f"EMP-{i:05d}" for i in range(1, n_employees + 1)
    ],
    "department": rng.choice(
        ["Sales", "HR", "IT", "Finance", "Support"],
        n_employees
    ),
    "experience_years": rng.integers(
        0, 25, n_employees
    ),
    "salary": rng.normal(
        65000, 18000, n_employees
    ).clip(22000, 150000).round(2),
    "joining_date": rng.choice(
        pd.date_range("2018-01-01", "2025-12-31"),
        n_employees
    ),
    "performance_rating": rng.choice(
        [1, 2, 3, 4, 5],
        n_employees,
        p=[0.05, 0.10, 0.30, 0.35, 0.20]
    ),
    "attrition": rng.binomial(
        1, 0.18, n_employees
    ),
})

employees.loc[5, "salary"] = np.nan
employees = pd.concat(
    [employees, employees.iloc[[0]]],
    ignore_index=True
)

employees.to_excel(
    RAW / "employees.xlsx",
    index=False
)

# -------------------------------------------------
# 3. SALES DATASET
# -------------------------------------------------

n_sales = 8000

sales = pd.DataFrame({
    "transaction_id": [
        f"TXN-{i:06d}" for i in range(1, n_sales + 1)
    ],
    "customer_id": rng.choice(
        customer_ids, n_sales
    ),
    "product": rng.choice(PRODUCTS, n_sales),
    "region": rng.choice(REGIONS, n_sales),
    "quantity": rng.integers(1, 8, n_sales),
    "unit_price": rng.uniform(
        500, 50000, n_sales
    ).round(2),
    "transaction_date": rng.choice(
        pd.date_range("2023-01-01", "2025-12-31"),
        n_sales
    ),
})

sales["revenue"] = (
    sales["quantity"] * sales["unit_price"]
).round(2)

sales = pd.concat(
    [sales, sales.iloc[[0]]],
    ignore_index=True
)

sales.to_json(
    RAW / "sales.json",
    orient="records",
    indent=2,
    date_format="iso"
)

# -------------------------------------------------
# 4. SUPPORT TICKETS DATASET
# -------------------------------------------------

n_tickets = 3000

categories = [
    "Billing",
    "Technical",
    "Delivery",
    "Account",
    "Product"
]

ticket_examples = {
    "Billing": [
        "I was charged twice for my subscription.",
        "Please explain the unexpected invoice amount.",
        "I need a refund for my payment."
    ],
    "Technical": [
        "The application crashes when I log in.",
        "I cannot access the dashboard.",
        "The system is showing an error."
    ],
    "Delivery": [
        "My order has not arrived yet.",
        "The delivery is delayed.",
        "I received the wrong product."
    ],
    "Account": [
        "I cannot reset my password.",
        "Please help me update my account.",
        "My account has been locked."
    ],
    "Product": [
        "The product is not working properly.",
        "I need information about product features.",
        "The item appears to be defective."
    ]
}

category_values = rng.choice(
    categories, n_tickets
)

ticket_texts = [
    rng.choice(ticket_examples[category])
    for category in category_values
]

tickets = pd.DataFrame({
    "ticket_id": [
        f"TKT-{i:05d}" for i in range(1, n_tickets + 1)
    ],
    "customer_id": rng.choice(
        customer_ids, n_tickets
    ),
    "ticket_text": ticket_texts,
    "category": category_values,
    "priority": rng.choice(
        ["Low", "Medium", "High", "Critical"],
        n_tickets,
        p=[0.25, 0.40, 0.25, 0.10]
    ),
    "sentiment": rng.choice(
        ["Positive", "Neutral", "Negative"],
        n_tickets,
        p=[0.15, 0.30, 0.55]
    ),
    "intent": rng.choice(
        ["Complaint", "Question", "Request", "Feedback"],
        n_tickets
    ),
    "created_date": rng.choice(
        pd.date_range("2024-01-01", "2025-12-31"),
        n_tickets
    ),
})

tickets.loc[10, "ticket_text"] = None

tickets.to_csv(
    RAW / "support_tickets.csv",
    index=False
)

# -------------------------------------------------
# COMPLETION SUMMARY
# -------------------------------------------------

print("\nSYNTHETIC DATA GENERATION COMPLETED")
print("-----------------------------------")

for file in RAW.iterdir():
    if file.is_file():
        print(f"{file.name}: {file.stat().st_size:,} bytes")

print("\nDataset records:")
print(f"Customers: {len(customers)}")
print(f"Employees: {len(employees)}")
print(f"Sales: {len(sales)}")
print(f"Support tickets: {len(tickets)}")

print("\nFiles saved in:", RAW)
