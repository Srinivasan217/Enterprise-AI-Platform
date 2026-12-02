
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
EXTERNAL = ROOT / "data" / "external"


class DataIngestionPipeline:

    def __init__(self):
        PROCESSED.mkdir(parents=True, exist_ok=True)
        EXTERNAL.mkdir(parents=True, exist_ok=True)

    # ----------------------------------
    # LOAD DATA
    # ----------------------------------

    def load_data(self):

        customers = pd.read_csv(
            RAW / "customers.csv"
        )

        employees = pd.read_excel(
            RAW / "employees.xlsx"
        )

        sales = pd.read_json(
            RAW / "sales.json"
        )

        tickets = pd.read_csv(
            RAW / "support_tickets.csv"
        )

        print("All four datasets loaded successfully.")

        return customers, employees, sales, tickets

    # ----------------------------------
    # CLEAN DATA
    # ----------------------------------

    def clean_data(
        self, customers, employees, sales, tickets
    ):

        datasets = {
            "customers": customers,
            "employees": employees,
            "sales": sales,
            "tickets": tickets
        }

        for name, df in datasets.items():

            before = len(df)

            df.drop_duplicates(inplace=True)

            removed = before - len(df)

            print(
                f"{name}: removed {removed} duplicates"
            )

        # Customer cleaning
        customers["age"] = pd.to_numeric(
            customers["age"], errors="coerce"
        )

        customers["monthly_spend"] = pd.to_numeric(
            customers["monthly_spend"], errors="coerce"
        )

        customers["age"] = customers["age"].fillna(
            customers["age"].median()
        )

        customers["monthly_spend"] = (
            customers["monthly_spend"].fillna(
                customers["monthly_spend"].median()
            )
        )

        customers["signup_date"] = pd.to_datetime(
            customers["signup_date"], errors="coerce"
        )

        customers["last_purchase_date"] = pd.to_datetime(
            customers["last_purchase_date"],
            errors="coerce"
        )

        # Employee cleaning
        employees["salary"] = pd.to_numeric(
            employees["salary"], errors="coerce"
        )

        employees["salary"] = employees["salary"].fillna(
            employees["salary"].median()
        )

        employees["joining_date"] = pd.to_datetime(
            employees["joining_date"], errors="coerce"
        )

        # Sales cleaning
        sales["transaction_date"] = pd.to_datetime(
            sales["transaction_date"], errors="coerce"
        )

        sales["revenue"] = pd.to_numeric(
            sales["revenue"], errors="coerce"
        )

        sales["revenue"] = sales["revenue"].fillna(
            sales["revenue"].median()
        )

        # Ticket cleaning
        tickets["ticket_text"] = (
            tickets["ticket_text"].fillna(
                "No ticket description provided"
            )
        )

        tickets["created_date"] = pd.to_datetime(
            tickets["created_date"], errors="coerce"
        )

        print("Data cleaning completed.")

        return customers, employees, sales, tickets

    # ----------------------------------
    # EXTERNAL REST API ENRICHMENT
    # ----------------------------------

    def enrich_countries(self, customers):

        countries = customers["country"].dropna().unique()

        results = []

        for country in countries:

            url = (
                "https://restcountries.com/v3.1/name/"
                f"{requests.utils.quote(country)}"
            )

            try:
                response = requests.get(
                    url,
                    params={
                        "fields": "name,capital,region,population"
                    },
                    timeout=10
                )

                response.raise_for_status()

                records = response.json()

                if not records:
                    raise ValueError("No country records returned")

                item = records[0]

                results.append({
                    "country": country,
                    "capital": (
                        item.get("capital") or [None]
                    )[0],
                    "world_region": item.get("region"),
                    "population": item.get("population")
                })

                print(f"Enriched: {country}")

            except (
                requests.RequestException,
                ValueError,
                KeyError,
                IndexError
            ) as exc:

                print(f"API warning for {country}: {exc}")

                results.append({
                    "country": country,
                    "capital": None,
                    "world_region": None,
                    "population": None
                })

        enrichment = pd.DataFrame(results)

        enrichment.to_csv(
            EXTERNAL / "country_enrichment.csv",
            index=False
        )

        enriched_customers = customers.merge(
            enrichment,
            on="country",
            how="left"
        )

        return enriched_customers

    # ----------------------------------
    # INNER, LEFT AND OUTER JOINS
    # ----------------------------------

    def merge_data(self, customers, sales, tickets):

        # Inner join
        inner = customers.merge(
            sales,
            on="customer_id",
            how="inner",
            suffixes=("_customer", "_sales")
        )

        # Left join
        left = customers.merge(
            sales,
            on="customer_id",
            how="left",
            suffixes=("_customer", "_sales")
        )

        # Outer join
        outer = customers.merge(
            sales,
            on="customer_id",
            how="outer",
            suffixes=("_customer", "_sales"),
            indicator=True
        )

        # Ticket-to-customer join
        ticket_customer = tickets.merge(
            customers,
            on="customer_id",
            how="left",
            suffixes=("_ticket", "_customer")
        )

        inner.to_csv(
            PROCESSED / "inner_join.csv",
            index=False
        )

        left.to_csv(
            PROCESSED / "left_join.csv",
            index=False
        )

        outer.to_csv(
            PROCESSED / "outer_join.csv",
            index=False
        )

        ticket_customer.to_csv(
            PROCESSED / "ticket_customer_join.csv",
            index=False
        )

        print("All joins completed and exported.")

        return inner, left, outer, ticket_customer

    # ----------------------------------
    # SAVE CLEAN DATASETS
    # ----------------------------------

    def save_clean_data(
        self, customers, employees, sales, tickets
    ):

        customers.to_csv(
            PROCESSED / "customers_clean.csv",
            index=False
        )

        employees.to_csv(
            PROCESSED / "employees_clean.csv",
            index=False
        )

        sales.to_csv(
            PROCESSED / "sales_clean.csv",
            index=False
        )

        tickets.to_csv(
            PROCESSED / "support_tickets_clean.csv",
            index=False
        )

        print("Clean datasets exported.")


if __name__ == "__main__":

    pipeline = DataIngestionPipeline()

    customers, employees, sales, tickets = (
        pipeline.load_data()
    )

    customers, employees, sales, tickets = (
        pipeline.clean_data(
            customers, employees, sales, tickets
        )
    )

    customers = pipeline.enrich_countries(customers)

    pipeline.save_clean_data(
        customers, employees, sales, tickets
    )

    pipeline.merge_data(
        customers, sales, tickets
    )

    print("\nDATA INGESTION PIPELINE COMPLETED.")
