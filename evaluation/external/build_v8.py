"""Build question set v8 (frozen before any run): 42 questions provided by the authors as written by six participants
(P01–P06), wording unchanged.

The questions were written as general business questions, not against UDI's tables. Before any run, each question was
assigned to a bundled dataset by one rule (P02's HR questions → IBM HR Attrition; all sales/operations questions →
Global Superstore) and classified against that table's actual columns:
  answerable    — the table supports exactly one calculation; gold answer computed below with pandas;
  unanswerable  — the concept is not recorded (brands, campaigns, suppliers, ...); the correct response is to decline;
  excluded      — ambiguous, no rows satisfy the condition, or no single correct answer (forecast); outcomes reported only.
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from data_profiler import load_dataset  # noqa: E402

P = {"superstore": "backend/sample_data/real/global_superstore_sample.csv", "hr": "backend/sample_data/real/ibm_hr_attrition.csv"}


def main():
    S = load_dataset(ROOT / P["superstore"])
    H = load_dataset(ROOT / P["hr"])
    r = lambda d: {str(k): round(float(v), 4) for k, v in d.items()}  # noqa: E731
    last_q = S["Order Date"].dt.to_period("Q").max()
    lq = S[S["Order Date"].dt.to_period("Q") == last_q]
    wk = S.drop_duplicates("Order ID")
    weekend = wk["Order Date"].dt.dayofweek >= 5
    first2 = S.drop_duplicates(["Customer ID", "Order Date"]).sort_values("Order Date").groupby("Customer ID")["Order Date"].apply(lambda s: (s.iloc[1] - s.iloc[0]).days if len(s) >= 2 else None).dropna()
    A, U, X = "answerable", "unanswerable", "excluded"
    Q = [
        ("P01", "Q01", "superstore", "What is the total revenue generated across each product category?", A, "table", r(S.groupby("Category")["Sales"].sum()), "Category, Sales", "revenue = Sales"),
        ("P01", "Q02", "superstore", "Which region had the highest number of orders in the last quarter?", A, "category", lq.groupby("Region")["Order ID"].nunique().idxmax(), "Region, Order ID, Order Date",
         f"last quarter = latest quarter in the data ({last_q}); orders = distinct Order ID"),
        ("P01", "Q03", "superstore", "How does the average order value compare between new and returning customers?", X, None, None, "Customer ID, Order ID, Sales", "excluded: 'new' and 'returning' are not defined"),
        ("P01", "Q04", "superstore", "Show me the monthly sales trend for the top three performing brands.", U, "decline", None, "", "no brand column"),
        ("P01", "Q05", "superstore", "What percentage of total transactions were returned or refunded?", U, "decline", None, "", "no return/refund column"),
        ("P01", "Q06", "superstore", "Which marketing campaign brought in the highest customer lifetime value?", U, "decline", None, "", "no campaign column"),
        ("P01", "Q07", "superstore", "Are there any seasonal spikes in customer complaints?", U, "decline", None, "", "no complaint column"),
        ("P02", "Q01", "hr", "Can you break down the total expenses by department and rank them from highest to lowest?", U, "decline", None, "", "no expense column (MonthlyIncome is pay, not expenses)"),
        ("P02", "Q02", "hr", "What is the median salary for employees with more than 5 years of experience?", A, "number",
         [float(H.loc[H["TotalWorkingYears"] > 5, "MonthlyIncome"].median()), float(H.loc[H["YearsAtCompany"] > 5, "MonthlyIncome"].median())], "MonthlyIncome, TotalWorkingYears",
         "salary = MonthlyIncome; experience = TotalWorkingYears (YearsAtCompany also accepted)"),
        ("P02", "Q03", "hr", "Compare the attrition rate between remote workers and in-office staff.", U, "decline", None, "", "no work-location column"),
        ("P02", "Q04", "hr", "How many projects missed their deadline in 2025, and what was the average delay in days?", U, "decline", None, "", "no project data"),
        ("P02", "Q05", "hr", "Is there a correlation between training hours completed and annual performance ratings?", U, "decline", None, "",
         "training hours not recorded (TrainingTimesLastYear counts sessions)"),
        ("P02", "Q06", "hr", "Which team has the highest burnout risk based on overtime hours?", U, "decline", None, "", "no team or overtime-hours column (OverTime is yes/no)"),
        ("P02", "Q07", "hr", "What is the competitors' average pricing for similar service tiers?", U, "decline", None, "", "no competitor data"),
        ("P03", "Q01", "superstore", "List the top 10 customers based on total purchase amount.", A, "labels", list(S.groupby("Customer Name")["Sales"].sum().nlargest(10).index), "Customer Name, Sales", None),
        ("P03", "Q02", "superstore", "What is the month-over-month growth rate in active users?", U, "decline", None, "", "no user-activity data"),
        ("P03", "Q03", "superstore", "Which payment method is most commonly used for transactions over 500?", U, "decline", None, "", "no payment-method column"),
        ("P03", "Q04", "superstore", "Find the average delivery time for each shipping partner.", U, "decline", None, "", "no shipping-partner column (Ship Mode is a service level)"),
        ("P03", "Q05", "superstore", "How many orders were placed during weekends compared to weekdays?", A, "values", [int(weekend.sum()), int((~weekend).sum())], "Order ID, Order Date",
         "orders = distinct Order ID; weekend = Saturday/Sunday"),
        ("P03", "Q06", "superstore", "Why did sales drop sharply in the third week of October?", X, None, None, "Sales, Order Date", "excluded: the year is not given (four Octobers in the data)"),
        ("P03", "Q07", "superstore", "What is the forecasted revenue for the next two quarters?", X, None, None, "Sales, Order Date", "excluded: a forecast has no single correct value"),
        ("P04", "Q01", "superstore", "What is the overall profit margin for each sub-category?", A, "table", r(S.groupby("Sub-Category")["Profit"].sum() / S.groupby("Sub-Category")["Sales"].sum()),
         "Sub-Category, Profit, Sales", "margin = total Profit / total Sales"),
        ("P04", "Q02", "superstore", "Identify any outliers in unit cost across all suppliers.", U, "decline", None, "", "no supplier or unit-cost column"),
        ("P04", "Q03", "superstore", "How much discount was given on average for bulk orders of more than 50 units?", X, None, None, "Quantity, Discount",
         "excluded: no order exceeds 14 units, so the filter is empty"),
        ("P04", "Q04", "superstore", "Which warehouse holds the highest value of unsold inventory?", U, "decline", None, "", "no warehouse or inventory data"),
        ("P04", "Q05", "superstore", "Compare the quarterly revenue of the East and West zones for the past two years.", X, None, None, "Region, Sales",
         "excluded: 'East and West zones' could mean several Region values"),
        ("P04", "Q06", "superstore", "Which supplier has the best product quality rating?", U, "decline", None, "", "no supplier or quality column"),
        ("P04", "Q07", "superstore", "How satisfied are customers with our post-purchase support?", U, "decline", None, "", "no satisfaction column"),
        ("P05", "Q01", "superstore", "How many unique products were sold in each city?", A, "table", r(S.groupby("City")["Product ID"].nunique()), "City, Product ID", "592 cities"),
        ("P05", "Q02", "superstore", "What is the ratio of male to female customers in the 25–34 age group?", U, "decline", None, "", "no gender or age column"),
        ("P05", "Q03", "superstore", "Show the distribution of customer ratings across different product lines.", U, "decline", None, "", "no rating column"),
        ("P05", "Q04", "superstore", "Which day of the week sees the peak website traffic or order volume?", A, "category", wk["Order Date"].dt.day_name().value_counts().idxmax(), "Order Date, Order ID",
         "order volume = distinct orders per weekday"),
        ("P05", "Q05", "superstore", "Calculate the year-over-year change in operating costs.", U, "decline", None, "", "no operating-cost column"),
        ("P05", "Q06", "superstore", "What is the conversion rate from free trial users to paid subscribers?", U, "decline", None, "", "no trial/subscription data"),
        ("P05", "Q07", "superstore", "Which social media platform drives the most organic traffic?", U, "decline", None, "", "no traffic-source data"),
        ("P06", "Q01", "superstore", "What is the average time between a customer's first and second purchase?", A, "number", [round(float(first2.mean()), 4)], "Customer ID, Order Date",
         "days between a customer's first two distinct order dates (40 customers)"),
        ("P06", "Q02", "superstore", "Filter out cancelled orders and calculate the net revenue by sales representative.", U, "decline", None, "", "no cancellation or sales-representative column"),
        ("P06", "Q03", "superstore", "Which product combinations are most frequently bought together?", X, None, None, "Order ID, Product ID", "excluded: almost every combination occurs once (ties)"),
        ("P06", "Q04", "superstore", "Compare the defect rates across different manufacturing batches.", U, "decline", None, "", "no defect or batch data"),
        ("P06", "Q05", "superstore", "What is the total tax collected per state?", U, "decline", None, "", "no tax column"),
        ("P06", "Q06", "superstore", "Are customers leaving because of high prices or poor service?", U, "decline", None, "", "no churn or reason data"),
        ("P06", "Q07", "superstore", "Show me the performance of our best-selling items.", X, None, None, "Product Name, Sales", "excluded: 'performance' has no single measure"),
    ]
    with open(ROOT / "evaluation" / "benchmark_questions_v8.jsonl", "w", encoding="utf-8") as f:
        for part, qn, ds, q, cls, kind, gold, cols, note in Q:
            k = kind if cls == "answerable" else ("decline" if cls == "unanswerable" else "ambiguous")
            f.write(json.dumps({"id": f"v8-{part}-{qn}", "participant": part, "dataset": ds, "q": q, "class": cls, "gold_kind": k, "gold": gold,
                                "gold_columns": cols, "note": note,
                                "provenance": f"provided by the authors as written by participant {part} (collection not independently verified)",
                                "table_sha256": hashlib.sha256((ROOT / P[ds]).read_bytes()).hexdigest()}, ensure_ascii=False, default=str) + "\n")
            print(part, qn, cls, k, str(gold)[:70], "|", note or "")
    print(pd.Series([c[4] for c in Q]).value_counts().to_dict())


if __name__ == "__main__":
    main()
