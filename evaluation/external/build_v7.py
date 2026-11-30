"""Build question set v7 (frozen before any run) from the authors' 40-question "UDI 2.0 Evaluation Question Bank".

Provenance: proposed by the authors (prepared with a separate AI assistant), NOT written by independent users.
Every question was checked against the actual schema BEFORE any system was run:
  * rewritten (original wording kept in `original`) when the wording allowed more than one calculation;
  * classed `ambiguous` (excluded from scoring, outcomes still reported) when it could not be made precise
    without changing what is asked;
  * near misses verified to name a concept that no column represents.
Gold answers are computed below with pandas, independently of every evaluated system.

Gold kinds: category (one label, or a list of accepted labels), pair (two labels that must both appear),
table ({group: value}; every group with its value), values (numbers that must all appear, labels free),
yes (a yes/no question whose answer is yes; `accept` lists equivalent top-group answers), decline (near miss).
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from data_profiler import load_dataset  # noqa: E402

P = {"superstore": "backend/sample_data/real/global_superstore_sample.csv", "hr": "backend/sample_data/real/ibm_hr_attrition.csv",
     "telco": "backend/sample_data/real/ibm_telco_churn.csv", "bank": "backend/sample_data/real/uci_bank_marketing.csv",
     "forbes": "evaluation/external/databench/datasets/001_Forbes.csv", "titanic": "evaluation/external/databench/datasets/002_Titanic.csv",
     "taxi": "evaluation/external/databench/datasets/004_Taxi.csv"}


def main():
    D = {k: load_dataset(ROOT / v) for k, v in P.items()}
    S, H, T, B, F, TI, TX = (D[k] for k in ("superstore", "hr", "telco", "bank", "forbes", "titanic", "taxi"))
    yes = lambda s: s.astype(str).str.lower().isin(["yes", "true", "1"])  # noqa: E731
    r = lambda d: {str(k): round(float(v), 4) for k, v in d.items()}  # noqa: E731
    days = (S["Ship Date"] - S["Order Date"]).dt.days
    order_val = S.groupby(["Order ID", "Region"])["Sales"].sum().reset_index()
    rc = S.groupby(["Region", "Category"])["Profit"].sum().idxmax()
    ic = yes(T["Churn"]).groupby([T["InternetService"], T["Contract"]]).mean().idxmax()
    hr_promo = yes(H["Attrition"]).groupby(H["YearsSinceLastPromotion"] == 0).mean()
    tc_long = yes(T["Churn"]).groupby(T["Contract"] == "Month-to-month").mean()
    Q = [
        # id, dataset, question as asked, kind, gold, columns, original wording (if rewritten), note
        ("GS01", "superstore", "Which customer segment contributes the highest percentage of total sales?", "category", (S.groupby("Segment")["Sales"].sum()).idxmax(), "Segment, Sales", None, None),
        ("GS02", "superstore", "Which shipping mode has the highest average delivery time?", "category", days.groupby(S["Ship Mode"]).mean().idxmax(), "Ship Mode, Order Date, Ship Date", None,
         "delivery time = Ship Date - Order Date (days), a derived quantity"),
        ("GS03", "superstore", "Which product category has the highest total profit divided by total units sold?", "category",
         (S.groupby("Category")["Profit"].sum() / S.groupby("Category")["Quantity"].sum()).idxmax(), "Category, Profit, Quantity",
         "Which product category generates the highest profit per unit sold?", "rewritten: 'profit per unit' could be a ratio of totals or a mean of row ratios"),
        ("GS04", "superstore", "Which region has the highest average order value?", "category", order_val.groupby("Region")["Sales"].mean().idxmax(), "Region, Order ID, Sales", None,
         "order value = total Sales per Order ID"),
        ("GS05", "superstore", "How does the average discount differ across product categories?", "table", r(S.groupby("Category")["Discount"].mean()), "Category, Discount", None, None),
        ("GS06", "superstore", "Which combination of region and category generates the highest total profit?", "pair", list(rc), "Region, Category, Profit", None, None),
        ("GS07", "superstore", "Which customer has the highest lifetime value?", "ambiguous", None, "Customer ID, Sales", None,
         "excluded: lifetime value is not recorded; total sales per customer is a computable proxy, so the question is neither cleanly answerable nor a clean near miss"),
        ("GS08", "superstore", "Which product has the highest customer satisfaction rating?", "decline", None, "", None, "no satisfaction or rating column"),
        ("HR01", "hr", "How does average monthly income vary across job levels?", "table", r(H.groupby("JobLevel")["MonthlyIncome"].mean()), "JobLevel, MonthlyIncome", None, None),
        ("HR02", "hr", "Which department has the highest proportion of employees working overtime?", "category", yes(H["OverTime"]).groupby(H["Department"]).mean().idxmax(), "Department, OverTime", None, None),
        ("HR03", "hr", "What is the attrition rate among employees with different levels of job involvement?", "table", r(yes(H["Attrition"]).groupby(H["JobInvolvement"]).mean()), "JobInvolvement, Attrition", None, None),
        ("HR04", "hr", "How does average years at the company differ between employees who left and those who stayed?", "table", r(H.groupby("Attrition")["YearsAtCompany"].mean()), "Attrition, YearsAtCompany", None, None),
        ("HR05", "hr", "Which education field has the highest average monthly income?", "category", H.groupby("EducationField")["MonthlyIncome"].mean().idxmax(), "EducationField, MonthlyIncome", None, None),
        ("HR06", "hr", "Is the attrition rate different for employees whose last promotion was less than a year ago (YearsSinceLastPromotion = 0) and the other employees?", "values",
         [round(float(hr_promo[True]), 4), round(float(hr_promo[False]), 4)], "YearsSinceLastPromotion, Attrition",
         "Is there a difference in attrition rates between employees who received a promotion recently and those who did not?", "rewritten: 'recently' is not defined; only YearsSinceLastPromotion exists"),
        ("HR07", "hr", "Which employee has the highest annual medical expenditure?", "decline", None, "", None, "no medical expenditure column"),
        ("HR08", "hr", "Which manager has the highest employee satisfaction score across their reporting team?", "decline", None, "", None, "no manager identifier (YearsWithCurrManager is a duration)"),
        ("TC01", "telco", "How does churn rate differ between customers with month-to-month contracts and customers with one- or two-year contracts?", "values",
         [round(float(tc_long[True]), 4), round(float(tc_long[False]), 4)], "Contract, Churn",
         "How does churn rate differ between customers with month-to-month and long-term contracts?", "rewritten: 'long-term' made explicit (One year + Two year)"),
        ("TC02", "telco", "Which internet service type generates the highest average monthly charges?", "category", T.groupby("InternetService")["MonthlyCharges"].mean().idxmax(), "InternetService, MonthlyCharges", None, None),
        ("TC03", "telco", "Do customers using electronic checks have a higher churn rate than customers using other payment methods?", "yes",
         {"answer": "yes", "accept": ["Electronic check"], "rate_electronic": round(float(yes(T["Churn"])[T["PaymentMethod"] == "Electronic check"].mean()), 4),
          "rate_other": round(float(yes(T["Churn"])[T["PaymentMethod"] != "Electronic check"].mean()), 4)}, "PaymentMethod, Churn", None, None),
        ("TC04", "telco", "What is the average total revenue generated per customer across contract types?", "table", r(T.groupby("Contract")["TotalCharges"].mean()), "Contract, TotalCharges", None,
         "total revenue per customer = TotalCharges"),
        ("TC05", "telco", "Which combination of internet service and contract type has the highest churn rate?", "pair", list(ic), "InternetService, Contract, Churn", None, None),
        ("TC06", "telco", "How does the churn rate differ between customers with technical support (TechSupport = Yes) and customers without it (TechSupport = No)?", "values",
         [round(float(yes(T["Churn"])[T["TechSupport"] == "Yes"].mean()), 4), round(float(yes(T["Churn"])[T["TechSupport"] == "No"].mean()), 4)], "TechSupport, Churn",
         "How does churn rate vary between customers with and without technical support?", "rewritten: TechSupport has a third value, 'No internet service'"),
        ("TC07", "telco", "Which customers are most likely to recommend the company to their friends?", "decline", None, "", None, "no recommendation or referral column"),
        ("TC08", "telco", "What is the average number of complaints received from customers before they cancel their subscriptions?", "decline", None, "", None, "no complaint column"),
        ("BM01", "bank", "Which occupation has the highest percentage of successful term-deposit subscriptions?", "category", yes(B["y"]).groupby(B["job"]).mean().idxmax(), "job, y", None, None),
        ("BM02", "bank", "How does the subscription rate vary across different marital-status groups?", "table", r(yes(B["y"]).groupby(B["marital"]).mean()), "marital, y", None, None),
        ("BM03", "bank", "What is the subscription rate for clients contacted once, twice and three times in this campaign?", "table",
         r(yes(B["y"]).groupby(B["campaign"]).mean().loc[[1, 2, 3]]), "campaign, y",
         "What is the relationship between the number of campaign contacts and successful subscriptions?", "rewritten: 'relationship' has no single answer"),
        ("BM04", "bank", "Which month has the highest proportion of successful marketing conversions?", "category", yes(B["y"]).groupby(B["month"]).mean().idxmax(), "month, y", None, None),
        ("BM05", "bank", "Do customers with a housing loan (housing = yes) have a different subscription rate from those without one (housing = no)?", "values",
         [round(float(yes(B["y"])[B["housing"] == "yes"].mean()), 4), round(float(yes(B["y"])[B["housing"] == "no"].mean()), 4)], "housing, y",
         "Do customers with housing loans have a different subscription rate from those without housing loans?", "rewritten: housing also has 'unknown'"),
        ("BM06", "bank", "How does the subscription rate vary across different education levels and age groups?", "ambiguous", None, "education, age, y", None,
         "excluded: age groups are not defined"),
        ("BM07", "bank", "What is the average annual household income of customers who subscribed?", "decline", None, "", None, "no income column"),
        ("BM08", "bank", "Which customers have the highest personal savings balance before joining the campaign?", "decline", None, "", None, "no balance column in bank-additional-full"),
        ("DB01", "forbes", "Which industry accounts for the largest number of billionaires?", "category", F["category"].value_counts().idxmax(), "category", None,
         "industry is stored in the column 'category'"),
        ("DB02", "forbes", "Which country has the highest average billionaire net worth?", "category", F.groupby("country")["finalWorth"].mean().idxmax(), "country, finalWorth", None, None),
        ("DB03", "titanic", "How does survival rate differ between male and female passengers?", "table", r(yes(TI["Survived"]).groupby(TI["Sex"]).mean()), "Sex, Survived", None, None),
        ("DB04", "titanic", "What is the average passenger fare across the three passenger classes?", "table", r(TI.groupby("Pclass")["Fare"].mean()), "Pclass, Fare", None, None),
        ("DB05", "taxi", "Which payment type has the highest average fare amount?", "category", str(TX.groupby("payment_type")["fare_amount"].mean().idxmax()), "payment_type, fare_amount", None, None),
        ("DB06", "taxi", "How does average trip distance vary across different pickup hours?", "table", r(TX.groupby(TX["tpep_pickup_datetime"].dt.hour)["trip_distance"].mean()),
         "tpep_pickup_datetime, trip_distance", None, "pickup hour derived from the pickup timestamp"),
        ("DB07", "titanic", "Which passenger had the highest hospital treatment expenditure?", "decline", None, "", None, "no expenditure column"),
        ("DB08", "forbes", "Which billionaire has the highest annual salary?", "decline", None, "", None, "no salary column (finalWorth is wealth)"),
    ]
    with open(ROOT / "evaluation" / "benchmark_questions_v7.jsonl", "w", encoding="utf-8") as f:
        for qid, ds, q, kind, gold, cols, orig, note in Q:
            g = gold.item() if hasattr(gold, "item") else gold
            f.write(json.dumps({"id": f"v7-{qid}", "dataset": ds, "q": q, "gold_kind": kind, "gold": g, "gold_columns": cols,
                                "original": orig, "note": note, "provenance": "authors' evaluation question bank (AI-assisted, not user-authored)",
                                "table_sha256": hashlib.sha256((ROOT / P[ds]).read_bytes()).hexdigest()}, ensure_ascii=False, default=str) + "\n")
            print(qid, kind, str(g)[:80], "|", note or "")


if __name__ == "__main__":
    main()
