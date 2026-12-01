"""Concept-grounding check: ask, do not substitute.

It runs after the validation gate has accepted the plan (so unknown names still get the gate's structured
INVALID_COLUMN error). The gate rejects column names that do not exist, but a planner (rule-based or LLM) can still map a concept
the table does not contain onto a real column ("average volunteer age" -> Volunteers, "commute time" ->
DistanceFromHome). This check runs after planning and before validation, for every planner. It extracts the phrases the
question asks about (the measure after "average/total/number of ...", the dimension after "which ... has", the noun
after "how many", the variable after "predict/forecast/outliers in ...") and requires each phrase to be grounded in ONE
column:

* its head word (last content word) must be a token of a column name (with light stemming and the curated synonyms),
  or a generic descriptor ("status", "type", ...) whose modifier is;
* any other content word must belong to the same column, or to no column at all (then it names the row entity, as in
  "passenger class" or "employee salary"). A modifier that belongs to a DIFFERENT column ("organization age", "partner
  age") makes the phrase a new concept, unless the phrase as a whole resembles the head column's name
  ("previous outcome" ~ poutcome).

An ungrounded phrase turns the answer into a clarification that names the closest real columns. "How many <noun>"
with an unknown noun is accepted as a row count only when the question also constrains real columns (a filter,
grouping or target); otherwise UDI asks what a row represents.
"""
from __future__ import annotations

import difflib
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

from semantics import column_tokens

# operations whose plan names a measure or dimension taken from the question
CHECKED_OPS = {"get_summary", "compare_groups", "analyze_trend", "forecast", "predict_value", "predict_class", "detect_anomalies",
               "pivot_table", "explain_change", "get_current_state", "calculate_correlation", "run_scenario", "query_records", "query_pipeline"}

# words that never carry the concept by themselves
GENERIC = {"rate", "rates", "share", "shares", "percentage", "percent", "proportion", "number", "numbers", "count", "counts", "amount",
           "amounts", "total", "totals", "overall", "unique", "distinct", "different", "average", "mean", "median", "typical", "figure",
           "figures", "data", "record", "records", "row", "rows", "entry", "entries", "observation", "observations", "sum", "maximum",
           "minimum", "max", "min", "highest", "lowest", "most", "least", "largest", "smallest", "biggest", "top", "bottom", "best",
           "worst", "all", "each", "every", "per", "the", "a", "an", "our", "my", "their", "its", "this", "that", "these", "those",
           "current", "latest", "recent", "last", "next", "previous_period", "monthly_", "trend", "trends", "distribution", "level",
           "levels", "breakdown", "split", "mix", "growth_", "change", "changes", "outlier", "outliers", "anomaly", "anomalies",
           "unusual", "odd", "values", "much", "many", "lot", "kind", "kinds", "sort", "sorts", "time", "times", "over",
           "factor", "factors", "variable", "variables", "column", "columns", "feature", "features", "driver", "drivers", "thing", "things",
           "attribute", "attributes", "metric", "metrics", "kpi", "kpis", "measure", "measures", "field", "fields", "one", "ones",
           "something", "anything", "everything", "stuff", "day", "days", "week", "weeks", "month", "months", "quarter", "quarters", "year", "years_", "date", "dates", "period", "periods"}
# heads that only describe another word ("marital status", "payment type")
DESCRIPTORS = {"status", "type", "types", "kind", "category", "categories", "class", "classes", "level", "group", "groups", "code", "codes",
               "id", "ids", "name", "names", "mode", "modes", "method", "methods", "option", "options", "field", "fields", "segment", "segments"}
STOPWORDS = set("of in for by per across among with from over at on to into within during between and or than as is are was were be been being "
                "has have had do does did done that who whom which when where why how what whose there it its they them their we our you your "
                "i me my he she his her the a an this these those any some no not without will would can could should may might must whether "
                "together above below under like more less if then else also only just usually often ever never already still very".split())
VERBS = set("generated generate generates produced produce produces received receive receives files file filed sees see seen sells sell sold "
            "earns earn earned makes make made gets get got brings bring brought uses use used pays pay paid shows show leads lead "
            "belongs belong belonged identify identifies took take takes contains contain contained employs employ employed look looks "
            "looked seem seems happen happens happened move moves moved tend tends stay stays go goes went change changed changes rise rises "
            "fall falls fell increase increased decrease decreased compare compared vary varies".split())
# common abbreviations in column names ("Total_Trans_Amt", "Total_Revolving_Bal")
ABBREV = {"amt": "amount", "bal": "balance", "trans": "transaction", "txn": "transaction", "trx": "transaction", "qty": "quantity",
          "num": "number", "avg": "average", "pct": "percent", "perc": "percent", "cnt": "count", "ct": "count", "cust": "customer",
          "prod": "product", "rev": "revenue", "dept": "department", "emp": "employee", "yr": "year", "mon": "month", "chng": "change",
          "chg": "change", "inc": "income", "util": "utilization", "addr": "address", "desc": "description", "dob": "birth",
          "mgr": "manager", "acct": "account", "freq": "frequency", "temp": "temperature", "pop": "population"}
# money words that refer to a column whose own name is only generic ("Total", "Amount")
MONEY = {"cost", "costs", "spend", "spending", "price", "value", "payment", "bill", "charge", "charges", "expenditure"}
# nouns for people: when the table's identifiers do not name another entity, they mean "the rows" ("how many employees")
PEOPLE = {"employee", "staff", "worker", "customer", "client", "member", "user", "person", "people", "respondent", "patient", "student",
          "passenger", "applicant", "participant", "subscriber", "guest", "buyer", "shopper", "reviewer"}
SKIP_AFTER_HOW_MANY = {"unique", "distinct", "different", "of", "the", "total"}


def _sing(t: str) -> str:
    if t.endswith(("us", "is", "ss")):
        return t
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z][a-z0-9]*", str(text).lower().replace("_", " "))


class Vocabulary:
    """Per-dataset tokens: column-name tokens per column and category-value tokens per column."""

    def __init__(self, df: pd.DataFrame, profile: Dict[str, Any]):
        from local_planner import ROW_NOUNS, SYNONYMS
        self.row_nouns = {_sing(w) for w in ROW_NOUNS} | {"people", "person"}
        self.columns = [c["name"] for c in profile["columns"]]
        # identifier and constant columns ("EmployeeNumber", "EmployeeCount") name the row entity, not a measure
        self.roles = {c["name"]: c.get("role") for c in profile["columns"]}
        self.entity_cols = {c["name"] for c in profile["columns"] if c.get("role") == "identifier" or c.get("unique_values", 2) <= 1}
        self.col_tokens: Dict[str, Set[str]] = {}
        for c in self.columns:
            toks = {_sing(t) for t in column_tokens(c) for t in _words(t)} | {_sing(t) for t in _words(c)}
            toks = {t for t in toks if t not in STOPWORDS and len(t) > 1}
            raw = set(_words(c)) | {w for t in column_tokens(c) for w in _words(t)}
            toks |= {_sing(ABBREV[t]) for t in raw | toks if t in ABBREV}
            syn = set()
            for group in SYNONYMS:
                if "time" in group:                       # date/day/time is too loose to ground a concept
                    continue
                g = {_sing(w) for w in group}
                if toks & g:
                    syn |= g
            self.col_tokens[c] = toks | syn
        # columns whose name is only generic ("Total"): money words ("total cost") refer to them
        self.money_cols = [c for c in self.columns if self.roles.get(c) == "numeric" and self.col_tokens[c] and self.col_tokens[c] <= ({"total", "grand", "amount", "sum"} | GENERIC)]
        ident = set()
        for c in self.columns:
            if self.roles.get(c) == "identifier":
                ident |= {t for t in self.col_tokens.get(c, set()) if t not in ("id", "number", "key", "no", "code", "num", "count")}
        self.entity_tokens = ident
        self._init_values(df, profile)

    def is_row_entity(self, token: str) -> bool:
        t = _sing(token)
        if t in self.entity_tokens:
            return True
        return t in PEOPLE and not (self.entity_tokens - PEOPLE)

    def _init_values(self, df: pd.DataFrame, profile: Dict[str, Any]) -> None:
        self.value_tokens: Set[str] = set()
        for c in profile["columns"]:
            if c.get("role") in ("categorical", "binary") and c.get("unique_values", 0) <= 400:
                for v in df[c["name"]].dropna().astype(str).unique()[:400]:
                    self.value_tokens |= {_sing(t) for t in _words(v) if len(t) > 2}

    def owners(self, token: str) -> List[str]:
        t = _sing(token)
        out = []
        for c, toks in self.col_tokens.items():
            if t in toks or any(len(k) >= 4 and len(t) >= 4 and (t.startswith(k) or k.startswith(t)) and abs(len(t) - len(k)) <= 3 for k in toks) \
                    or any(len(t) >= 4 and t in k and len(k) <= len(t) + 2 for k in toks) \
                    or any(len(t) >= 6 and len(k) >= 6 and os.path.commonprefix([t, k]).__len__() >= max(6, int(0.75 * min(len(t), len(k)))) for k in toks):
                # "class" in "pclass"; shared stem: "survivor" ~ "survived"
                out.append(c)
        return out

    def is_value(self, token: str) -> bool:
        return _sing(token) in self.value_tokens


PATTERNS = [
    # measure after an aggregation word
    r"\b(?:average|mean|median|total|sum of|sum|maximum|minimum|max|min|typical|overall)\s+((?:[a-z][a-z0-9]*\s*){1,4})",
    r"\b(?:number of|count of|share of|percentage of|proportion of|distribution of|trend in|trend of|outliers in|anomalies in|unusual)\s+((?:[a-z][a-z0-9]*\s*){1,4})",
    r"\b(?:predict|forecast|estimate|drives|drive|affects|affect|correlated with|related to|relates to|linked to)\s+((?:[a-z][a-z0-9]*\s*){1,4})",
    # dimension after which / by / per / across
    r"\bwhich\s+((?:[a-z][a-z0-9]*\s*){1,4})",
    r"\b(?:by|per|across|for each)\s+((?:[a-z][a-z0-9]*\s*){1,3})",
]


def _cut(phrase_words: List[str]) -> List[str]:
    out = []
    for w in phrase_words:
        if w in STOPWORDS or w in VERBS or (out and len(w) > 4 and w.endswith(("ed", "en")) and not w.endswith(("een", "den"))):
            break                                          # a verb or participle ends the noun phrase ("discount given")
        out.append(w)
    return out


def concept_phrases(question: str) -> List[Tuple[str, List[str]]]:
    q = " ".join(_words(re.sub(r"'[^']*'|\"[^\"]*\"", " ", question)))      # quoted literals are values, not concepts
    found: List[Tuple[str, List[str]]] = []
    for pat in PATTERNS:
        for m in re.finditer(pat, q):
            ws = _cut(m.group(1).split())
            ws = [w for w in ws if w not in GENERIC]
            if ws:
                found.append(("phrase", ws))
    m = re.search(r"\bhow many\s+((?:[a-z][a-z0-9]*\s*){1,4})", q)
    if m:
        ws = [w for w in m.group(1).split() if w not in SKIP_AFTER_HOW_MANY]
        ws = _cut(ws)
        ws = [w for w in ws if w not in GENERIC]
        if ws:
            found.append(("count", ws))
    return found


def _grounded(words: List[str], vocab: Vocabulary) -> Tuple[bool, List[str]]:
    content = [w for w in words if w not in GENERIC]
    if not content:
        return True, []
    head = content[-1]
    mods = content[:-1]
    head_cols = vocab.owners(head)
    if not head_cols and head in MONEY and vocab.money_cols:
        head_cols = list(vocab.money_cols)
    if not head_cols and (head in DESCRIPTORS or _sing(head) in DESCRIPTORS) and mods:
        head, mods = mods[-1], mods[:-1]
        head_cols = vocab.owners(head)
    if not head_cols:
        return (vocab.is_value(head) and not mods), [head]
    # telegraphic "measure dimension" ("revenue event", "population index zone"): a categorical head after a numeric measure
    if head_cols and mods and all(vocab.roles.get(c) in ("categorical", "binary") for c in head_cols):
        lead = [vocab.owners(m) for m in mods]
        if lead and all(o and all(vocab.roles.get(c) == "numeric" for c in o) for o in lead) and len({tuple(o) for o in lead}) == 1:
            return True, []
    for c in head_cols:
        ok = True
        for m in mods:
            mc = [x for x in vocab.owners(m) if x not in vocab.entity_cols]
            if c in mc or vocab.is_value(m) or _sing(m) in vocab.row_nouns or vocab.is_row_entity(m):
                continue                                   # same column, a category value, or the row entity ("employee salary")
            if not mc:
                ok = False                                 # an unknown modifier makes a new concept ("sick days", "volunteer age")
                break
            whole = difflib.SequenceMatcher(None, "".join(content), "".join(_words(c))).ratio()
            if whole < 0.6:
                ok = False
                break
        if ok:
            return True, []
    return False, content


def check(question: str, plan: Any, df: pd.DataFrame, profile: Dict[str, Any], vocab: Optional[Vocabulary] = None) -> Optional[Dict[str, Any]]:
    """None when every requested concept is grounded; otherwise {'phrase', 'question', 'options'} for a clarification."""
    if getattr(plan, "operation", None) not in CHECKED_OPS or getattr(plan, "uses_previous_context", False) or getattr(plan, "needs_clarification", False):
        return None
    vocab = vocab or Vocabulary(df, profile)
    for kind, words in concept_phrases(question):
        if kind == "count":
            ok, missing = _grounded(words, vocab)
            content = [w for w in words if w not in GENERIC]
            if not ok and content and all(vocab.is_row_entity(w) for w in content):
                ok = True                                  # "how many employees" in a table of employees: count the rows
            real = set(vocab.columns)
            constrained = bool(plan.filters or any(g in real for g in (plan.group_by or [])) or plan.target_column in real)
            if ok or constrained:
                continue
            phrase = " ".join(words)
            return {"phrase": phrase, "options": [],
                    "question": f"This table has no column for '{phrase}'. Each row is one record: should I count the records, or is '{phrase}' "
                                f"something the table does not contain?"}
        ok, missing = _grounded(words, vocab)
        if not ok:
            phrase = " ".join(words)
            near = difflib.get_close_matches(phrase.replace(" ", ""), [c.lower().replace("_", "").replace(" ", "") for c in vocab.columns], n=3, cutoff=0.3)
            lookup = {c.lower().replace("_", "").replace(" ", ""): c for c in vocab.columns}
            opts = [lookup[n] for n in near]
            for w in missing:
                for c in vocab.owners(w):
                    if c not in opts:
                        opts.append(c)
            opts = opts[:4]
            hint = f" The closest columns are {', '.join(opts)}." if opts else ""
            return {"phrase": phrase, "options": opts,
                    "question": f"I could not find '{phrase}' in this table, so I will not substitute another column.{hint} "
                                f"Which column did you mean, or is this information not in the data?"}
    return None
