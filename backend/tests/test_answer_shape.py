"""Answer shape (lists of N, yes/no) and the pipeline fixes made with it."""
import pandas as pd

import answer_shape as A
from pipeline_engine import run_steps, validate_steps


def test_detect_lists_and_booleans():
    assert A.detect("List the top 3 countries with the most sales.") == {"shape": "list", "n": 3, "bottom": False, "exists": False}
    assert A.detect("What are the 4 least common hair colors?")["bottom"] is True
    assert A.detect("Which 2 regions had the fewest orders?") == {"shape": "list", "n": 2, "bottom": True, "exists": False}
    assert A.detect("Were there any orders above 500?") == {"shape": "boolean", "n": None, "bottom": False, "exists": True}
    assert A.detect("Is the average age above 30?")["shape"] == "boolean"
    for q in ("What is the average fare?", "How many orders were returned?", "Can you show sales by region?"):
        assert A.detect(q)["shape"] is None
    assert A.detect("Which country sells most?")["shape"] not in ("list", "boolean")


def test_compose_list_from_ranking_both_directions():
    res = {"metrics": {"Groups": 4}, "ranking": ["A", "B", "C", "D"], "ranking_ascending": False}
    assert A.compose("List the top 2 regions by sales", A.detect("List the top 2 regions by sales"), "compare_groups", res, {})["answer"] == ["A", "B"]
    q = "List the bottom 2 regions by sales"
    assert A.compose(q, A.detect(q), "compare_groups", res, {})["answer"] == ["D", "C"]
    assert A.compose("List the top 5 regions", A.detect("List the top 5 regions"), "compare_groups", res, {}) is None   # not enough groups


def test_compose_list_from_records_and_booleans():
    res = {"metrics": {"Matching records": 9}, "table": [{"row": 1, "Fare": 9.0}, {"row": 2, "Fare": 8.0}, {"row": 3, "Fare": 7.0}]}
    q = "Report the 2 highest fares"
    assert A.compose(q, A.detect(q), "query_records", res, {"target_column": "Fare"})["answer"] == [9.0, 8.0]
    q = "Are there any fares above 5?"
    assert A.compose(q, A.detect(q), "query_records", res, {})["answer"] is True
    q = "Is the average age above 30?"
    assert A.compose(q, A.detect(q), "get_summary", {"metrics": {"Average of Age": 34.9}}, {})["answer"] is True
    assert A.compose("Is the average age below 30?", A.detect("Is the average age below 30?"), "get_summary", {"metrics": {"Average of Age": 34.9}}, {})["answer"] is False
    # a pipeline already answers in the right shape; nothing is overridden
    assert A.compose(q, A.detect(q), "query_pipeline", {"metrics": {"Answer": True}}, {}) is None


def test_planner_hint_only_for_shaped_questions():
    assert "list of 3" in A.planner_hint(A.detect("List the top 3 products"))
    assert "yes or no" in A.planner_hint(A.detect("Is there any order above 500?"))
    assert A.planner_hint(A.detect("Which product sells most?")) == ""


def test_pipeline_reduce_on_table_reads_label_column_and_count_alias():
    df = pd.DataFrame({"flag": ["N", "N", "Y", "N", "Y", "Z"]})
    steps = validate_steps([{"step": "value_counts", "column": "flag"}, {"step": "head", "n": 2}, {"step": "reduce", "agg": "list"}], df, lambda n: n)
    assert run_steps(steps, df)[0] == ["N", "Y"]
    steps = validate_steps([{"step": "groupby", "by": ["flag"], "agg": "count"}, {"step": "filter", "column": "count", "operator": "gt", "value": 1},
                            {"step": "reduce", "agg": "count"}], df, lambda n: n)
    assert run_steps(steps, df)[0] == 2


def test_mode_and_record_answers_read_off_verified_results():
    q = "What's the most common payment method?"
    assert A.detect(q)["shape"] == "mode"
    assert A.compose(q, A.detect(q), "get_summary", {"metrics": {"Records": 7043, "Most common": "Electronic check"}}, {})["answer"] == "Electronic check"
    q = "Which customer has the highest total charge?"
    rows = [{"row": 5, "TotalCharges": 8684.8, "customerID": "2889-FPWRM", "gender": "Male"}]
    assert A.compose(q, A.detect(q), "query_records", {"metrics": {"Matching records": 7032}, "table": rows}, {"target_column": "TotalCharges"})["answer"] == "2889-FPWRM"
    q = "What is the gender of the customer with the highest total charge?"
    assert A.compose(q, A.detect(q), "query_records", {"metrics": {}, "table": rows}, {"target_column": "TotalCharges"})["answer"] == "Male"


def test_grounding_abbreviations_generic_totals_and_people_nouns():
    import grounding
    from data_profiler import profile_dataframe
    df = pd.DataFrame({"CLIENTNUM": range(50), "Total_Trans_Amt": range(50), "Total_Revolving_Bal": range(50),
                       "Gender": ["M", "F"] * 25})
    v = grounding.Vocabulary(df, profile_dataframe(df))
    assert v.owners("transaction") and v.owners("balance")
    df2 = pd.DataFrame({"Invoice ID": [f"I{i}" for i in range(40)], "Total": [float(i % 13) + 0.5 for i in range(40)], "Branch": ["A", "B"] * 20})
    v2 = grounding.Vocabulary(df2, profile_dataframe(df2))
    assert grounding._grounded(["total", "cost"], v2)[0]
    assert not v2.is_row_entity("employee")            # a sales table keyed by invoice: employees are not its rows
    df3 = pd.DataFrame({"satisfaction_level": [0.1 * (i % 10) for i in range(40)], "Department": ["sales", "it"] * 20})
    assert grounding.Vocabulary(df3, profile_dataframe(df3)).is_row_entity("employees")
