
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT / "notebooks" / "01_data_ingestion_and_eda.ipynb"

cells = []

def add_markdown(content):
    cells.append(nbf.v4.new_markdown_cell(content))

def add_code(content):
    cells.append(nbf.v4.new_code_cell(content))


add_markdown("""
# Day 1 — Data Ingestion, Cleaning and Exploratory Data Analysis

## Project: Enterprise AI Customer Intelligence & Operations Platform

This notebook documents the Day 1 data engineering and exploratory data
analysis workflow.

### Objectives
1. Load CSV, Excel and JSON datasets.
2. Inspect data quality, missing values and duplicates.
3. Review cleaned datasets and data types.
4. Inspect inner, left and outer joins.
5. Review external country enrichment data.
6. Perform exploratory data analysis.
7. Display the five generated charts.
8. Review the EDA summary report.
""")

add_markdown("## 1. Import libraries and configure project paths")

add_code("""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image

ROOT = Path.cwd()

# Support running the notebook from the project root or notebooks folder.
if not (ROOT / "data").exists():
    ROOT = ROOT.parent

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
EXTERNAL = ROOT / "data" / "external"
REPORTS = ROOT / "reports"

print("Project root:", ROOT)
print("Raw data folder exists:", RAW.exists())
print("Processed data folder exists:", PROCESSED.exists())
print("Reports folder exists:", REPORTS.exists())
""")

add_markdown("## 2. Load the four raw datasets")

add_code("""
customers_raw = pd.read_csv(RAW / "customers.csv")
employees_raw = pd.read_excel(RAW / "employees.xlsx")
sales_raw = pd.read_json(RAW / "sales.json")
tickets_raw = pd.read_csv(RAW / "support_tickets.csv")

raw_datasets = {
    "Customers": customers_raw,
    "Employees": employees_raw,
    "Sales": sales_raw,
    "Support Tickets": tickets_raw,
}

for name, df in raw_datasets.items():
    print(f"{name}: {df.shape[0]} rows, {df.shape[1]} columns")
""")

add_markdown("## 3. Inspect sample records")

add_code("""
for name, df in raw_datasets.items():
    print("\\\\n" + "=" * 60)
    print(name)
    display(df.head())
""")

add_markdown("## 4. Inspect data quality")

add_code("""
quality_results = []

for name, df in raw_datasets.items():
    quality_results.append({
        "Dataset": name,
        "Rows": len(df),
        "Columns": len(df.columns),
        "Missing Cells": int(df.isna().sum().sum()),
        "Duplicate Rows": int(df.duplicated().sum()),
    })

quality_report = pd.DataFrame(quality_results)
display(quality_report)
""")

add_markdown("## 5. Review cleaned datasets")

add_code("""
customers = pd.read_csv(
    PROCESSED / "customers_clean.csv",
    parse_dates=["signup_date", "last_purchase_date"]
)

employees = pd.read_csv(
    PROCESSED / "employees_clean.csv",
    parse_dates=["joining_date"]
)

sales = pd.read_csv(
    PROCESSED / "sales_clean.csv",
    parse_dates=["transaction_date"]
)

tickets = pd.read_csv(
    PROCESSED / "support_tickets_clean.csv",
    parse_dates=["created_date"]
)

clean_datasets = {
    "Customers": customers,
    "Employees": employees,
    "Sales": sales,
    "Support Tickets": tickets,
}

for name, df in clean_datasets.items():
    print(f"\\\\n{name}: {df.shape}")
    display(df.head())
""")

add_markdown("## 6. Verify cleaned data types")

add_code("""
for name, df in clean_datasets.items():
    print("\\\\n" + name)
    display(df.dtypes.to_frame("Data Type"))
""")

add_markdown("## 7. Compare raw and cleaned row counts")

add_code("""
row_comparison = []

for name in raw_datasets:
    raw_count = len(raw_datasets[name])
    clean_count = len(clean_datasets[name])

    row_comparison.append({
        "Dataset": name,
        "Raw Rows": raw_count,
        "Cleaned Rows": clean_count,
        "Rows Removed": raw_count - clean_count,
    })

display(pd.DataFrame(row_comparison))
""")

add_markdown("## 8. Review generated joins")

add_code("""
join_files = [
    "inner_join.csv",
    "left_join.csv",
    "outer_join.csv",
    "ticket_customer_join.csv",
]

for filename in join_files:
    path = PROCESSED / filename
    print(f"\\\\n{filename}")

    if path.exists():
        joined_df = pd.read_csv(path)
        print("Shape:", joined_df.shape)
        display(joined_df.head())
    else:
        print("File not found:", path)
""")

add_markdown("## 9. Review external API enrichment")

add_code("""
enrichment_file = EXTERNAL / "country_enrichment.csv"

if enrichment_file.exists():
    enrichment = pd.read_csv(enrichment_file)
    print("Enrichment data shape:", enrichment.shape)
    display(enrichment)
else:
    print("Country enrichment file not found.")
""")

add_markdown("## 10. Exploratory analysis")

add_code("""
print("Customer summary")
display(customers.describe(include="all").T)

print("Employee summary")
display(employees.describe(include="all").T)

print("Sales summary")
display(sales.describe(include="all").T)

print("Support ticket summary")
display(tickets.describe(include="all").T)
""")

add_markdown("### Monthly revenue")

add_code("""
if {"transaction_date", "revenue"}.issubset(sales.columns):
    monthly_revenue = (
        sales.assign(month=sales["transaction_date"].dt.to_period("M"))
        .groupby("month")["revenue"]
        .sum()
        .sort_index()
    )
    display(monthly_revenue.to_frame("Revenue"))
""")

add_markdown("### Customer subscription and churn overview")

add_code("""
if {"subscription_type", "churn"}.issubset(customers.columns):
    display(
        customers.groupby("subscription_type")["churn"]
        .agg(["count", "mean"])
        .rename(columns={"mean": "Churn Rate"})
    )
""")

add_markdown("## 11. Display the five generated EDA charts")

add_code("""
chart_files = [
    "01_monthly_revenue.png",
    "02_regional_revenue.png",
    "03_customer_spending.png",
    "04_spending_vs_inactivity.png",
    "05_churn_by_subscription.png",
]

for filename in chart_files:
    chart_path = REPORTS / filename
    print(filename)

    if chart_path.exists():
        display(Image(filename=str(chart_path)))
    else:
        print("Chart not found:", chart_path)
""")

add_markdown("## 12. Read the EDA summary report")

add_code("""
summary_path = REPORTS / "eda_summary.txt"

if summary_path.exists():
    print(summary_path.read_text(encoding="utf-8"))
else:
    print("EDA summary report not found.")
""")

add_markdown("""
## 13. Day 1 completion review

This notebook brings together the Day 1 data ingestion and EDA outputs.

Review the outputs above to confirm:
- All four raw datasets load successfully.
- Cleaned datasets load successfully.
- Date columns are parsed as datetime values.
- Join files are available.
- External enrichment output is available.
- Five EDA charts are displayed.
- The EDA summary report is readable.

**Note:** The notebook displays the outputs generated by the existing
pipeline. It does not independently rerun or replace the ingestion pipeline.
""")

notebook = nbf.v4.new_notebook()
notebook["cells"] = cells
notebook["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
    },
}

NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, NOTEBOOK_PATH)

print("Day 1 notebook created successfully:")
print(NOTEBOOK_PATH)
print("Total cells:", len(cells))
