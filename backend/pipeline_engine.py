"""Verified query pipeline (operation `query_pipeline`).

Questions that no fixed operation expresses ("the source of wealth of the youngest billionaire", "how many passengers
travelled without siblings", "is every name unique?", "the top 3 fares paid by survivors") are planned as a short,
typed list of steps instead of code. The steps are checked against the data before anything runs (every column must
exist at the point it is used, filter values must occur in the data, at most 10 steps, the last step must produce a
value, a list or a yes/no), and they are executed by this interpreter with pandas: no generated code is ever executed,
and every intermediate result is shown to the user.

Steps (all fields except `step` optional):
  filter        column, operator (eq ne gt gte lt lte in contains isnull notnull), value / values
  sort          column, order (asc|desc)
  head / tail   n
  groupby       by [columns], agg (count sum mean median min max nunique), column (the measure; omit for count)
                -> a table with the `by` columns and a column named `value`
  value_counts  column -> a table with the column and `count`, most frequent first
  derive        column, arith (add sub mul div), other_column, name -> adds a computed column
  select        column -> that column of the current table
  reduce        agg (first last list unique count nunique sum mean median min max std)
  test          operator, value -> True/False on the current value
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from errors import UDIError

STEP_KINDS = {"filter", "sort", "head", "tail", "groupby", "value_counts", "derive", "select", "reduce", "test"}
MAX_STEPS = 10
GROUP_AGGS = {"count", "sum", "mean", "median", "min", "max", "nunique"}
REDUCE_AGGS = {"first", "last", "list", "unique", "count", "nunique", "sum", "mean", "median", "min", "max", "std"}
COMPARE = {"eq", "ne", "gt", "gte", "lt", "lte", "in", "contains", "isnull", "notnull"}


def _num(v: Any) -> Optional[float]:
    try:
        return float(str(v).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def _norm(v: Any) -> str:
    return re.sub(r"\s+", " ", str(v).strip().casefold())


_BOOL = {"1": "true", "0": "false", "yes": "true", "no": "false", "y": "true", "n": "false", "1.0": "true", "0.0": "false"}


def _vnorm(v: Any, s: Optional[pd.Series] = None) -> str:
    """Normalised text of a filter value; yes/no and 1/0 mean True/False on a boolean column."""
    t = _norm(v)
    if s is None:
        return t
    labels = set(s.dropna().astype(str).map(_norm).unique())
    if pd.api.types.is_bool_dtype(s) or labels <= {"true", "false"}:
        return _BOOL.get(t, t)
    if labels <= {"yes", "no"}:
        return {"true": "yes", "false": "no"}.get(_BOOL.get(t, t), t)
    return t


def _get(step: Any, key: str):
    return step.get(key) if isinstance(step, dict) else getattr(step, key, None)


# ----------------------------------------------------------------------------- validation (before execution)
def validate_steps(steps: List[Any], df: pd.DataFrame, resolve) -> List[Dict[str, Any]]:
    """Canonicalise column names and check the pipeline is well formed. `resolve(name)` maps a user/LLM column name to a
    real column or raises INVALID_COLUMN. Returns the steps as plain dicts."""
    if not steps:
        raise UDIError("INVALID_PLAN", "The query pipeline is empty.")
    if len(steps) > MAX_STEPS:
        raise UDIError("INVALID_PLAN", f"The query pipeline has {len(steps)} steps; at most {MAX_STEPS} are allowed.")
    cols = list(df.columns)
    state = "table"                      # table | series | scalar
    out: List[Dict[str, Any]] = []

    def col_ok(name: Optional[str], what: str) -> str:
        if not name:
            raise UDIError("INVALID_PLAN", f"The '{what}' step needs a column.")
        if name in cols:
            return name
        alias = {"count": "value", "value": "count", "counts": "count", "frequency": "count", "total": "value"}.get(str(name).lower())
        if alias in cols:                # after groupby/value_counts the LLM often names the aggregate 'count' or 'value'
            return alias
        real = resolve(name)
        if real not in cols:
            raise UDIError("INVALID_COLUMN", f"'{name}' is not available at this step of the query (available: {', '.join(map(str, cols[:12]))}).")
        return real

    for i, st in enumerate(steps, 1):
        kind = _get(st, "step")
        if kind not in STEP_KINDS:
            raise UDIError("INVALID_PLAN", f"Unknown query step '{kind}'.")
        d = {"step": kind}
        if kind in ("filter", "sort", "groupby", "value_counts", "derive", "select") and state != "table":
            raise UDIError("INVALID_PLAN", f"Step {i} ('{kind}') needs a table, but the previous step produced a single {state}.")
        if kind == "filter":
            op = _get(st, "operator") or "eq"
            if op not in COMPARE:
                raise UDIError("INVALID_PLAN", f"Unknown filter operator '{op}'.")
            c = col_ok(_get(st, "column"), "filter")
            d.update(column=c, operator=op, value=_get(st, "value"), values=_get(st, "values"))
            if op in ("eq", "ne", "in") and c in df.columns and not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c]):
                wanted = d["values"] if op == "in" else [d["value"]]
                present = {_norm(v) for v in df[c].dropna().astype(str).unique()}
                missing = [w for w in (wanted or []) if w is not None and _vnorm(w, df[c]) not in present]
                if missing:
                    sample = ", ".join(map(str, df[c].dropna().astype(str).value_counts().index[:8]))
                    raise UDIError("INVALID_FILTER", f"'{missing[0]}' does not occur in '{c}'. Values include {sample}.",
                                   details={"column": c, "value": missing[0]})
            if op in ("gt", "gte", "lt", "lte") and c in df.columns and pd.api.types.is_numeric_dtype(df[c]) and _num(d["value"]) is None:
                raise UDIError("INVALID_PLAN", f"The comparison on '{c}' needs a number, not '{d['value']}'.")
        elif kind == "sort":
            d.update(column=col_ok(_get(st, "column"), "sort"), order=_get(st, "order") or "desc")
        elif kind in ("head", "tail"):
            n = _get(st, "n") or 1
            d.update(n=max(1, min(int(n), 1000)))
        elif kind == "groupby":
            by = _get(st, "by") or ([_get(st, "column")] if _get(st, "column") and not _get(st, "agg") else None)
            if not by:
                raise UDIError("INVALID_PLAN", "The 'groupby' step needs the columns to group by.")
            by = [col_ok(b, "groupby") for b in by]
            agg = _get(st, "agg") or "count"
            if agg not in GROUP_AGGS:
                raise UDIError("INVALID_PLAN", f"Unknown group aggregation '{agg}'.")
            measure = _get(st, "column") if _get(st, "by") else None
            measure = col_ok(measure, "groupby") if measure else None
            if agg not in ("count", "nunique") and measure is None:
                raise UDIError("INVALID_PLAN", f"'{agg}' per group needs a measure column.")
            d.update(by=by, agg=agg, column=measure)
            cols = by + ["value"]
        elif kind == "value_counts":
            c = col_ok(_get(st, "column"), "value_counts")
            d.update(column=c)
            cols = [c, "count"]
        elif kind == "derive":
            a, b = col_ok(_get(st, "column"), "derive"), col_ok(_get(st, "other_column"), "derive")
            arith = _get(st, "arith") or "div"
            if arith not in ("add", "sub", "mul", "div"):
                raise UDIError("INVALID_PLAN", f"Unknown arithmetic '{arith}'.")
            name = _get(st, "name") or f"{a} {arith} {b}"
            d.update(column=a, other_column=b, arith=arith, name=name)
            cols = cols + [name]
        elif kind == "select":
            d.update(column=col_ok(_get(st, "column"), "select"))
            state = "series"
        elif kind == "reduce":
            agg = _get(st, "agg") or "first"
            if agg not in REDUCE_AGGS:
                raise UDIError("INVALID_PLAN", f"Unknown reduction '{agg}'.")
            if state == "scalar":
                raise UDIError("INVALID_PLAN", "Nothing left to reduce.")
            d.update(agg=agg)
            state = "series" if agg in ("list", "unique") else "scalar"
        elif kind == "test":
            op = _get(st, "operator") or "eq"
            if op not in ("eq", "ne", "gt", "gte", "lt", "lte"):
                raise UDIError("INVALID_PLAN", f"Unknown test operator '{op}'.")
            d.update(operator=op, value=_get(st, "value"))
            state = "scalar"
        out.append(d)
    if state == "table":
        raise UDIError("INVALID_PLAN", "The query pipeline must end with a value, a list or a yes/no (add 'select' and 'reduce').")
    return out


# ----------------------------------------------------------------------------- execution
def _compare(s: pd.Series, op: str, value: Any, values: Optional[List[Any]] = None) -> pd.Series:
    if op == "isnull":
        return s.isna()
    if op == "notnull":
        return s.notna()
    if pd.api.types.is_numeric_dtype(s) and op not in ("contains",):
        if op == "in":
            vals = [_num(v) for v in values or []]
            return s.isin(vals)
        v = _num(value)
        if v is None:
            return pd.Series(False, index=s.index)
        return {"eq": s == v, "ne": s != v, "gt": s > v, "gte": s >= v, "lt": s < v, "lte": s <= v}[op]
    if pd.api.types.is_datetime64_any_dtype(s) and op in ("eq", "ne", "gt", "gte", "lt", "lte"):
        v = pd.to_datetime(value, errors="coerce")
        return {"eq": s == v, "ne": s != v, "gt": s > v, "gte": s >= v, "lt": s < v, "lte": s <= v}[op]
    t = s.astype(str).map(_norm)
    if op == "contains":
        return t.str.contains(_norm(value), regex=False, na=False)
    if op == "in":
        return t.isin({_vnorm(v, s) for v in values or []})
    if op in ("eq", "ne"):
        m = t == _vnorm(value, s)
        return m if op == "eq" else ~m & s.notna()
    nv = _num(value)
    sn = pd.to_numeric(s, errors="coerce")
    if nv is None:
        return pd.Series(False, index=s.index)
    return {"gt": sn > nv, "gte": sn >= nv, "lt": sn < nv, "lte": sn <= nv}[op]


def _plain(v: Any) -> Any:
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    return v


def describe(step: Dict[str, Any]) -> str:
    k = step["step"]
    if k == "filter":
        val = step.get("values") if step["operator"] == "in" else step.get("value")
        return f"keep rows where {step['column']} {step['operator']} {val}" if step["operator"] not in ("isnull", "notnull") else f"keep rows where {step['column']} is {'missing' if step['operator'] == 'isnull' else 'present'}"
    if k == "sort":
        return f"sort by {step['column']} ({'highest' if step['order'] == 'desc' else 'lowest'} first)"
    if k in ("head", "tail"):
        return f"take the {'first' if k == 'head' else 'last'} {step['n']} row(s)"
    if k == "groupby":
        return f"group by {', '.join(step['by'])} and take the {step['agg']}" + (f" of {step['column']}" if step.get("column") else " of rows")
    if k == "value_counts":
        return f"count rows per {step['column']}"
    if k == "derive":
        return f"compute {step['name']} = {step['column']} {step['arith']} {step['other_column']}"
    if k == "select":
        return f"take column {step['column']}"
    if k == "reduce":
        return f"reduce to the {step['agg']}"
    return f"test whether the value {step['operator']} {step.get('value')}"


def run_steps(steps: List[Dict[str, Any]], data: pd.DataFrame) -> Tuple[Any, pd.DataFrame, List[str]]:
    cur: Any = data
    last_table = data
    trace: List[str] = []
    for st in steps:
        k = st["step"]
        if k == "filter":
            cur = cur[_compare(cur[st["column"]], st["operator"], st.get("value"), st.get("values")).fillna(False)]
        elif k == "sort":
            cur = cur.sort_values(st["column"], ascending=st["order"] == "asc", na_position="last", kind="mergesort")
        elif k == "head":
            cur = cur.head(st["n"])
        elif k == "tail":
            cur = cur.tail(st["n"])
        elif k == "groupby":
            g = cur.groupby(st["by"], dropna=True)
            if st["agg"] == "count" and not st.get("column"):
                res = g.size()
            elif st["agg"] == "nunique":
                res = g[st["column"]].nunique() if st.get("column") else g.size()
            else:
                res = getattr(g[st["column"]] if st.get("column") else g, st["agg"])()
            cur = res.rename("value").reset_index().sort_values("value", ascending=False, kind="mergesort")
        elif k == "value_counts":
            vc = cur[st["column"]].dropna().value_counts()
            cur = vc.rename_axis(st["column"]).rename("count").reset_index()
        elif k == "derive":
            a = pd.to_numeric(cur[st["column"]], errors="coerce")
            b = pd.to_numeric(cur[st["other_column"]], errors="coerce")
            cur = cur.copy()
            cur[st["name"]] = {"add": a + b, "sub": a - b, "mul": a * b, "div": a / b.replace(0, np.nan)}[st["arith"]]
        elif k == "select":
            last_table = cur
            cur = cur[st["column"]]
        elif k == "reduce":
            # a reduce applied to a table reads its first column (the label column of a groupby / value_counts result)
            s = cur if isinstance(cur, pd.Series) else (cur.iloc[:, 0] if len(cur.columns) else pd.Series(dtype=object))
            agg = st["agg"]
            if agg == "count":
                cur = int(s.notna().sum()) if isinstance(cur, pd.Series) else int(len(cur))
            elif agg == "nunique":
                cur = int(s.nunique(dropna=True))
            elif agg == "first":
                nn = s.dropna()
                cur = _plain(nn.iloc[0]) if len(nn) else None
            elif agg == "last":
                nn = s.dropna()
                cur = _plain(nn.iloc[-1]) if len(nn) else None
            elif agg == "list":
                cur = [_plain(v) for v in s.dropna().tolist()[:200]]
            elif agg == "unique":
                cur = [_plain(v) for v in pd.unique(s.dropna())[:200]]
            else:
                num = pd.to_numeric(s, errors="coerce").dropna()
                cur = _plain(getattr(num, agg)()) if len(num) else None
        elif k == "test":
            v = cur
            if isinstance(v, list):
                v = len(v)
            a, b = _num(v), _num(st.get("value"))
            if a is not None and b is not None:
                cur = {"eq": a == b, "ne": a != b, "gt": a > b, "gte": a >= b, "lt": a < b, "lte": a <= b}[st["operator"]]
            else:
                same = _norm(v) == _norm(st.get("value"))
                cur = same if st["operator"] == "eq" else (not same if st["operator"] == "ne" else False)
            cur = bool(cur)
        if isinstance(cur, pd.DataFrame):
            last_table = cur
        trace.append(describe(st) + (f" → {len(cur):,} row(s)" if isinstance(cur, (pd.DataFrame, pd.Series)) else ""))
    return cur, last_table, trace


def query_pipeline(vp, ctx) -> Dict[str, Any]:
    from result_formatter import make_result, records
    answer, table, trace = run_steps([s.model_dump() for s in vp.plan.pipeline], vp.data)
    shown = "yes" if answer is True else "no" if answer is False else (", ".join(map(str, answer[:10])) + (" …" if len(answer) > 10 else "") if isinstance(answer, list) else
                                                                    (f"{answer:,.4g}" if isinstance(answer, float) else str(answer)))
    summary = f"Answer: {shown}. Steps: " + "; ".join(trace) + "."
    metrics = {"Answer": answer, "Rows used": int(len(vp.data))}
    if isinstance(answer, list):
        metrics["Items"] = len(answer)
    return make_result("query_pipeline", summary, title="Verified query", metrics=metrics,
                       table=records(table.head(20)) if isinstance(table, pd.DataFrame) else None, table_title="Last intermediate table (first 20 rows)",
                       assumptions=["Answered by a verified query pipeline: each step was checked against the data and executed by UDI (no generated code)."])
