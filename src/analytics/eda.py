
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)


class ExploratoryDataAnalysis:

    def __init__(self):
        self.customers = pd.read_csv(
            DATA / "customers_clean.csv"
        )

        self.sales = pd.read_csv(
            DATA / "sales_clean.csv"
        )

        self.employees = pd.read_csv(
            DATA / "employees_clean.csv"
        )

        self.tickets = pd.read_csv(
            DATA / "support_tickets_clean.csv"
        )

    def numerical_summary(self):

        print("\nCUSTOMER SUMMARY")
        print(self.customers.describe(include="all"))

        print("\nSALES SUMMARY")
        print(self.sales.describe(include="all"))

        print("\nEMPLOYEE SUMMARY")
        print(self.employees.describe(include="all"))

        print("\nTICKET SUMMARY")
        print(self.tickets.describe(include="all"))

    def generate_charts(self):

        # 1. Monthly revenue trend - line chart

        sales = self.sales.copy()

        sales["transaction_date"] = pd.to_datetime(
            sales["transaction_date"]
        )

        monthly = (
            sales.groupby(
                sales["transaction_date"].dt.to_period("M")
            )["revenue"].sum()
        )

        monthly.index = monthly.index.astype(str)

        plt.figure(figsize=(12, 5))
        monthly.plot(kind="line", marker="o")
        plt.title("Monthly Revenue Trend")
        plt.xlabel("Month")
        plt.ylabel("Revenue")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(REPORTS / "01_monthly_revenue.png")
        plt.close()

        # 2. Regional revenue - bar chart

        regional = sales.groupby(
            "region"
        )["revenue"].sum()

        plt.figure(figsize=(8, 5))
        regional.plot(kind="bar")
        plt.title("Revenue by Region")
        plt.xlabel("Region")
        plt.ylabel("Total Revenue")
        plt.tight_layout()
        plt.savefig(REPORTS / "02_regional_revenue.png")
        plt.close()

        # 3. Customer spending - histogram

        plt.figure(figsize=(8, 5))
        self.customers["monthly_spend"].hist(bins=30)
        plt.title("Customer Monthly Spending Distribution")
        plt.xlabel("Monthly Spend")
        plt.ylabel("Number of Customers")
        plt.tight_layout()
        plt.savefig(REPORTS / "03_customer_spending.png")
        plt.close()

        # 4. Customer spending vs churn - scatter chart

        plt.figure(figsize=(8, 5))
        plt.scatter(
            self.customers["monthly_spend"],
            self.customers["days_inactive"],
            c=self.customers["churn"],
            alpha=0.5
        )
        plt.title("Customer Spending vs Inactivity")
        plt.xlabel("Monthly Spend")
        plt.ylabel("Days Inactive")
        plt.tight_layout()
        plt.savefig(REPORTS / "04_spending_vs_inactivity.png")
        plt.close()

        # 5. Churn by subscription type - bar chart

        churn = self.customers.groupby(
            "subscription_type"
        )["churn"].mean() * 100

        plt.figure(figsize=(8, 5))
        churn.plot(kind="bar")
        plt.title("Churn Rate by Subscription Type")
        plt.xlabel("Subscription Type")
        plt.ylabel("Churn Rate (%)")
        plt.tight_layout()
        plt.savefig(REPORTS / "05_churn_by_subscription.png")
        plt.close()

        print("\nFive visualizations generated.")

    def create_report(self):

        report = []

        report.append(
            "ENTERPRISE AI PLATFORM - EDA REPORT\n"
        )

        report.append(
            "====================================\n"
        )

        datasets = {
            "Customers": self.customers,
            "Employees": self.employees,
            "Sales": self.sales,
            "Support Tickets": self.tickets
        }

        for name, df in datasets.items():

            report.append(f"\n{name}\n")
            report.append("-" * 40 + "\n")
            report.append(
                f"Rows: {len(df)}\n"
            )
            report.append(
                f"Columns: {len(df.columns)}\n"
            )
            report.append(
                f"Missing values: {df.isna().sum().sum()}\n"
            )
            report.append(
                f"Duplicate rows: {df.duplicated().sum()}\n"
            )

        report.append(
            "\nTOTAL SALES REVENUE\n"
        )

        report.append(
            f"{self.sales['revenue'].sum():,.2f}\n"
        )

        report.append(
            "\nCUSTOMER CHURN RATE\n"
        )

        report.append(
            f"{self.customers['churn'].mean() * 100:.2f}%\n"
        )

        report.append(
            "\nTICKET CATEGORY DISTRIBUTION\n"
        )

        report.append(
            self.tickets["category"]
            .value_counts()
            .to_string()
        )

        report.append("\n")

        (REPORTS / "eda_summary.txt").write_text(
            "".join(report),
            encoding="utf-8"
        )

        print("EDA report exported.")


if __name__ == "__main__":

    eda = ExploratoryDataAnalysis()

    eda.numerical_summary()

    eda.generate_charts()

    eda.create_report()

    print("\nEDA COMPLETED SUCCESSFULLY.")
