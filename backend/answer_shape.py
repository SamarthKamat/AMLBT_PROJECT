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


def detect(question: str) -> Dict[str, Any]:
    """{'shape': 'boolean'|'list'|None, 'n': int|None, 'bottom': bool, 'exists': bool}."""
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
            if tgt and len(rows) >= n and all(tgt in r for r in rows[:n]):
                return {"answer": [r[tgt] for r in rows[:n]], "note": f"'{tgt}' of the first {n} verified records in the requested order."}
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
