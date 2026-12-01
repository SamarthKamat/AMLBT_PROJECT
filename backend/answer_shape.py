"""Answer shape: make UDI answer in the form the question asks for.

Many business questions ask for a yes/no ("Are there any orders above 500?") or a list of N values ("List the top 3
regions by sales"). A ranking or a record listing computes the right table but its headline is a count or a single
value. This module (1) detects the expected shape from the wording, deterministically; (2) gives the planner a hint so
it can use the verified query pipeline; and (3) when the plan was a ranking, a record listing or a summary, reads the
requested list or yes/no off that verified result. Every value it reports comes from the executed plan's result; it
never computes anything the result does not contain, and it reports nothing when the shape cannot be read safely.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_N = r"(\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten)"
_RANK = r"(top|bottom|first|last|highest|lowest|largest|smallest|biggest|oldest|youngest|longest|shortest|most|least|fewest|greatest|maximum|minimum|cheapest|priciest|best|worst)"
_BOOL = re.compile(r"^\s*(is|are|was|were|do|does|did|has|have|had|will|should|can)\b", re.I)
_LIST_PATTERNS = [
    re.compile(rf"\b{_RANK}\s+{_N}\b", re.I),
    re.compile(rf"\b{_N}\s+(?:\w+\s+){{0,1}}{_RANK}\b", re.I),
    re.compile(rf"\b(?:list|name|report|identify|mention|give|show)\b(?:\s+\w+){{0,3}}?\s+{_N}\b", re.I),
    re.compile(rf"\b(?:which|what)\s+(?:are\s+)?(?:the\s+)?{_N}\b", re.I),
]
_BOTTOM = re.compile(r"\b(bottom|least|lowest|smallest|fewest|youngest|shortest|minimum|cheapest|worst|last)\b", re.I)
_EXIST = re.compile(r"\b(any|anyone|anybody|anything|there)\b", re.I)
_CMP = re.compile(r"\b(above|over|more than|greater than|higher than|exceeds?|exceeding|at least|below|under|less than|lower than|fewer than|at most)\s+\$?(-?[\d,]*\.?\d+)", re.I)


def _int(tok: str) -> Optional[int]:
    tok = tok.lower()
    if tok in _WORDS:
        return _WORDS[tok]
    try:
        v = int(tok)
    except ValueError:
        return None
    return v if 1 <= v <= 100 else None


_MODE = re.compile(r"\b(most (?:common|frequent|popular|usual|prevalent)|mode)\b", re.I)
_SPLIT = re.compile(r"\b(?:with|who|whose|that|which has|has|had|having|where|among)\b", re.I)
_STOP = set("what which who is are was were the a an of for in on by to do does did list name give report show identify enumerate provide "
            "mention top bottom highest lowest largest smallest most least first last value values".split())


def _toks(text: str) -> set:
    out = set()
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(text)).replace("_", " ")   # customerID -> customer ID
    for t in re.findall(r"[a-z][a-z0-9]*", spaced.lower()):
        if t in _STOP or len(t) < 3:
            continue
        out.add(t[:-1] if t.endswith("s") and not t.endswith("ss") and len(t) > 3 else t)
    return out


def asked_column(question: str, columns: List[str], exclude: List[str]) -> Optional[str]:
    """The column whose name the question asks for, read from the words before 'with/who/that/has ...'
    ("the payment method of the purchase with the highest total" -> Payment)."""
    head = _SPLIT.split(question, maxsplit=1)[0]
    want = _toks(head)
    first = _toks(re.split(r"\bof\b", head, maxsplit=1)[0]) if re.search(r"\bof\b", head) else set()   # "the gender of the customer"
    best, score = None, 0
    for c in columns:
        if c in exclude or c == "row":
            continue
        ct = _toks(c)
        sc = len(want & ct) + len(first & ct)
        if sc > score or (sc == score and sc and best is not None and len(ct) < len(_toks(best))):
            best, score = c, sc
    return best if score else None


def detect(question: str) -> Dict[str, Any]:
    """{'shape': 'boolean'|'list'|'mode'|None, 'n': int|None, 'bottom': bool, 'exists': bool}."""
    q = question.strip()
    if _BOOL.match(q) and not re.match(r"^\s*can you\b", q, re.I):
        return {"shape": "boolean", "n": None, "bottom": False, "exists": bool(_EXIST.search(q))}
    for pat in _LIST_PATTERNS:
        for m in pat.finditer(q):
            nums = [g for g in m.groups() if g and _int(g) is not None]
            if nums:
                n = _int(nums[0])
                if n and n > 1:
                    return {"shape": "list", "n": n, "bottom": bool(_BOTTOM.search(q)), "exists": False}
    if _MODE.search(q):
        return {"shape": "mode", "n": None, "bottom": False, "exists": False}
    if re.match(r"^\s*(which|what|who)\b", q, re.I) and re.search(r"\b(highest|lowest|largest|smallest|biggest|most|least|maximum|minimum|oldest|youngest|longest|shortest|first|last)\b", q, re.I):
        return {"shape": "record", "n": None, "bottom": bool(_BOTTOM.search(q)), "exists": False}
    return {"shape": None, "n": None, "bottom": False, "exists": False}


def planner_hint(shape: Dict[str, Any]) -> str:
    if shape.get("shape") == "list":
        return (f"Expected answer: a list of {shape['n']} values. Use query_pipeline ending with reduce list (e.g. sort, head {shape['n']}, select, "
                f"reduce list; or value_counts / groupby, then head {shape['n']}, select the label column, reduce list).")
    if shape.get("shape") == "boolean":
        return ("Expected answer: yes or no. Use query_pipeline ending with test (for 'are there any ...': filter, reduce count, test gt 0; "
                "for 'is X above N': compute X, then test gt N).")
    return ""


def _first(x: Any) -> Optional[float]:
    try:
        return float(str(x).replace(",", ""))
    except (TypeError, ValueError):
        return None


def compose(question: str, shape: Dict[str, Any], operation: str, result: Dict[str, Any], plan: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Read the requested list / yes-no off a verified result. Returns {'answer': value, 'note': text} or None."""
    kind = shape.get("shape")
    if not kind or operation == "query_pipeline" or not result:
        return None
    m = result.get("metrics") or {}
    if kind == "list":
        n = shape["n"]
        if operation == "compare_groups" and result.get("ranking"):
            ranking: List[Any] = result["ranking"]
            asc = result.get("ranking_ascending", False)
            want_low = shape["bottom"]
            ordered = ranking if want_low == asc else list(reversed(ranking))
            if len(ordered) < n:
                return None
            return {"answer": ordered[:n], "note": f"The {n} {'lowest' if want_low else 'highest'} groups of the verified ranking."}
        if operation == "query_records":
            tgt = plan.get("target_column")
            rows = result.get("table") or []
            col = asked_column(question, list(rows[0].keys()), [tgt] if tgt else []) if rows else None
            col = col or tgt
            if col and len(rows) >= n and all(col in r for r in rows[:n]):
                return {"answer": [r[col] for r in rows[:n]], "note": f"'{col}' of the first {n} verified records in the requested order."}
        return None
    if kind == "mode":
        if "Most common" in m:
            return {"answer": m["Most common"], "note": "the most common value in the verified distribution."}
        if operation == "compare_groups" and m.get("Top group") is not None:
            return {"answer": m["Top group"], "note": "the top group of the verified ranking."}
        return None
    if kind == "record":
        rows = result.get("table") or []
        if operation == "query_records" and rows:
            tgt = plan.get("target_column")
            col = asked_column(question, list(rows[0].keys()), [tgt] if tgt else [])
            if col:
                return {"answer": rows[0][col], "note": f"'{col}' of the top verified record."}
        return None
    # boolean
    if operation == "query_records" and shape.get("exists") and "Matching records" in m:
        return {"answer": bool(m["Matching records"] > 0), "note": f"{m['Matching records']:,} verified record(s) match the condition."}
    c = _CMP.search(question)
    if c and operation in ("get_summary", "get_current_state") and m:
        val = _first(next(iter(m.values())))
        thr = _first(c.group(2))
        if val is not None and thr is not None:
            w = c.group(1).lower()
            if w in ("at least",):
                ans = val >= thr
            elif w in ("at most",):
                ans = val <= thr
            elif w.startswith(("above", "over", "more", "greater", "higher", "exceed")):
                ans = val > thr
            else:
                ans = val < thr
            return {"answer": bool(ans), "note": f"The verified value {val:,.4g} compared with {thr:,.4g}."}
    return None
