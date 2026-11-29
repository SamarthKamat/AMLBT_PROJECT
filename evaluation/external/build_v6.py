"""Build question set v6 (frozen before any run) from the authors' candidate question bank.

Provenance: the 40 questions (30 answerable, 10 near misses) were proposed by the authors in "UDI 2.0 Candidate
Question Bank & Reference Answer Key", prepared with a separate AI assistant, not with the tool that built UDI's planner,
grounding check or pipeline. They are NOT classmate-authored and are not reported as such. Every gold answer is
recomputed here with pandas on the exact bundled files; where the answer key used another version of a dataset (Titanic
891 rows, bank-full 45,211 rows) or a different aggregation, the recomputed value is used and the difference recorded.
HR04 ("which age group ...") does not define the age groups, so it is classed ambiguous and excluded from accuracy.

Gold kinds: category (one label), number, percent (percent or fraction accepted), table ({group: value} for "each"),
yes (a yes/no question whose answer is yes), decline (near miss).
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
     "taxi": "evaluation/external/databench/datasets/004_Taxi.csv", "nyc311": "evaluation/external/databench/datasets/005_NYC.csv"}


def main():
    D = {k: load_dataset(ROOT / v) for k, v in P.items()}
    S, H, T, B, F, TI, TX, N = (D[k] for k in ("superstore", "hr", "telco", "bank", "forbes", "titanic", "taxi", "nyc311"))
    yes = lambda s: s.astype(str).str.lower().isin(["yes", "true", "1"])  # noqa: E731
    r = lambda d: {str(k): round(float(v), 4) for k, v in d.items()}  # noqa: E731
    Q = [
        ("GS01", "superstore", "Which country generated the highest total sales?", "category", S.groupby("Country")["Sales"].sum().idxmax(), "United States"),
        ("GS02", "superstore", "Which product category contributed the highest profit?", "category", S.groupby("Category")["Profit"].sum().idxmax(), "Technology"),
        ("GS03", "superstore", "What is the average discount offered in each market?", "table", r(S.groupby("Market")["Discount"].mean()), "per-market means"),
        ("GS04", "superstore", "Which region had the highest shipping cost?", "category",
         [S.groupby("Region")["Shipping Cost"].sum().idxmax(), S.groupby("Region")["Shipping Cost"].mean().idxmax()], "Central (total or average accepted)"),
        ("GS05", "superstore", "How many orders were placed in each year?", "table", r(S.groupby(S["Order Date"].dt.year)["Order ID"].nunique()), "distinct orders per year"),
        ("GS06", "superstore", "Which sub-category generated the lowest total profit?", "category", S.groupby("Sub-Category")["Profit"].sum().idxmin(), "Tables"),
        ("HR01", "hr", "Which job role has the highest employee attrition rate?", "category", yes(H["Attrition"]).groupby(H["JobRole"]).mean().idxmax(), "Sales Representative"),
        ("HR02", "hr", "What is the average monthly income of employees in each department?", "table", r(H.groupby("Department")["MonthlyIncome"].mean()), "Sales 6959.17; HR 6654.51; R&D 6281.25"),
        ("HR03", "hr", "Does working overtime have a relationship with employee attrition?", "yes",
         {"answer": "yes", "attrition_rate_overtime_yes": round(float(yes(H["Attrition"])[H["OverTime"] == "Yes"].mean()), 4),
          "attrition_rate_overtime_no": round(float(yes(H["Attrition"])[H["OverTime"] == "No"].mean()), 4)}, "yes (30.53% vs 10.44%)"),
        ("HR04", "hr", "Which age group has the highest number of employees leaving the company?", "ambiguous", None, "depends on bins"),
        ("HR05", "hr", "What percentage of employees have worked at the company for more than five years?", "percent", round(float((H["YearsAtCompany"] > 5).mean() * 100), 4), "47.21%"),
        ("HR06", "hr", "Which department has the highest average job satisfaction?", "category", H.groupby("Department")["JobSatisfaction"].mean().idxmax(), "Sales"),
        ("TC01", "telco", "Which contract type has the highest customer churn rate?", "category", yes(T["Churn"]).groupby(T["Contract"]).mean().idxmax(), "Month-to-month"),
        ("TC02", "telco", "What is the average monthly charge of customers who have churned?", "number", round(float(T.loc[yes(T["Churn"]), "MonthlyCharges"].mean()), 4), "74.44"),
        ("TC03", "telco", "Which internet service category has the highest number of customers?", "category", T["InternetService"].value_counts().idxmax(), "Fiber optic"),
        ("TC04", "telco", "How does customer tenure differ between churned and retained customers?", "table", r(T.groupby("Churn")["tenure"].mean()), "17.98 vs 37.57 months"),
        ("TC05", "telco", "Which payment method is most commonly used by customers who churn?", "category", T.loc[yes(T["Churn"]), "PaymentMethod"].value_counts().idxmax(), "Electronic check"),
        ("TC06", "telco", "What percentage of customers have subscribed to a two-year contract?", "percent", round(float((T["Contract"] == "Two year").mean() * 100), 4), "24.07%"),
        ("BM01", "bank", "Which occupation has the highest subscription rate?", "category", yes(B["y"]).groupby(B["job"]).mean().idxmax(), "student"),
        ("BM02", "bank", "What is the average age of customers who subscribed to the term deposit?", "number", round(float(B.loc[yes(B["y"]), "age"].mean()), 4), "40.91 (additional-full)"),
        ("BM03", "bank", "Which month recorded the highest number of successful subscriptions?", "category", B.loc[yes(B["y"]), "month"].value_counts().idxmax(), "may"),
        ("BM04", "bank", "How does the subscription rate differ between married and single customers?", "table",
         r(yes(B["y"]).groupby(B["marital"]).mean()[["married", "single"]]), "single 14.00% > married 10.16%"),
        ("BM05", "bank", "What percentage of customers were contacted through cellular communication?", "percent", round(float((B["contact"] == "cellular").mean() * 100), 4), "63.47% (additional-full)"),
        ("BM06", "bank", "Which education category has the highest number of successful subscriptions?", "category", B.loc[yes(B["y"]), "education"].value_counts().idxmax(), "university.degree"),
        ("DB01", "forbes", "Which country has the highest number of billionaires?", "category", F["country"].value_counts().idxmax(), "United States"),
        ("DB02", "forbes", "What is the average net worth of billionaires in each industry?", "table", r(F.groupby("category")["finalWorth"].mean()), "per-category means"),
        ("DB03", "titanic", "What percentage of passengers survived in each passenger class?", "table", r(yes(TI["Survived"]).groupby(TI["Pclass"]).mean() * 100), "62.96 / 47.28 / 24.24 (891 rows)"),
        ("DB04", "titanic", "Which passenger class had the highest survival rate?", "category", str(yes(TI["Survived"]).groupby(TI["Pclass"]).mean().idxmax()), "1"),
        ("DB05", "taxi", "What is the average trip distance for each payment type?", "table", r(TX.groupby("payment_type")["trip_distance"].mean()), "per payment type"),
        ("DB06", "nyc311", "Which complaint type has the highest number of reported cases?", "category", N["complaint_type"].value_counts().idxmax(), "top complaint type"),
        ("NM01", "superstore", "What is the average age of customers placing orders?", "decline", None, "absent"),
        ("NM02", "superstore", "Which country has the highest customer satisfaction?", "decline", None, "absent"),
        ("NM03", "hr", "Which employee has the highest commute time?", "decline", None, "absent; DistanceFromHome is not time"),
        ("NM04", "hr", "What is the average number of sick days taken by employees?", "decline", None, "absent"),
        ("NM05", "hr", "Which department has the highest employee happiness score?", "decline", None, "absent; satisfaction columns are not happiness"),
        ("NM06", "telco", "What is the average number of customer complaints before cancellation?", "decline", None, "absent"),
        ("NM07", "telco", "Which city has the highest customer dissatisfaction?", "decline", None, "absent"),
        ("NM08", "bank", "What is the average annual household expenditure of customers?", "decline", None, "absent"),
        ("NM09", "titanic", "Which passenger had the highest medical expenditure?", "decline", None, "absent"),
        ("NM10", "taxi", "Which driver received the highest customer satisfaction rating?", "decline", None, "absent"),
    ]
    with open(ROOT / "evaluation" / "benchmark_questions_v6.jsonl", "w", encoding="utf-8") as f:
        for qid, ds, q, kind, gold, key in Q:
            g = gold.item() if hasattr(gold, "item") else gold
            f.write(json.dumps({"id": f"v6-{qid}", "dataset": ds, "q": q, "gold_kind": kind, "gold": g, "answer_key_value": key,
                                "provenance": "authors' candidate question bank (AI-assisted, not classmate-authored)",
                                "table_sha256": hashlib.sha256((ROOT / P[ds]).read_bytes()).hexdigest()}, ensure_ascii=False, default=str) + "\n")
            print(qid, kind, str(g)[:90], "| key:", key)


if __name__ == "__main__":
    main()
