"""Check what a written answer says about the highest and lowest rows against the right table.

Only plain claims are read: a clause that names a row and calls it highest, lowest or next. When a clause
could be about something else, it is left alone, so a pass here does not prove the answer is right.
"""
from __future__ import annotations

import json
import re
from itertools import combinations
from pathlib import Path
from typing import Any

# How answers call the numeric columns of tables that have several. Without an entry, a claim is
# wrong only if it is wrong for every column.
COLUMN_WORDS = json.loads(
    (Path(__file__).resolve().parent.parent / "evals" / "answer_columns.json").read_text(encoding="utf-8"))

HIGH, LOW = "最高|最多|最大|最長", "最低|最少|最小|最短"
NEXT = "(?<!再)(?:其次|次之)|次高|排名?第二|並列第二|居次"  # "再其次" is the third place, not the second.
CLAIM = re.compile(f"(?P<high>{HIGH})|(?P<low>{LOW})|(?P<next>{NEXT})")
# "The 3 highest", "the gap between the highest and lowest", "not the highest": not about one row.
NOT_ONE_ROW = re.compile(
    rf"(?:{HIGH}|{LOW})[的之]?\s*前?\s*(?:\d+|[兩二三四五六七八九十])\s*[家位筆名個項列種大]|前\s*(?:\d+|[兩二三四五六七八九十])"
    r"|相差|差距|之間|介於|不是|並非|未必|不代表|不能")

FALL = re.compile("降|跌|減|負|衰退")


def _label_pattern(value: Any) -> str | None:
    text = str(value)
    if month := re.fullmatch(r"(\d{4})-(\d{2})(?:-01(?:T.*)?)?", text):
        year, number = month[1], int(month[2])
        return (rf"(?<!\d)(?:{year}\s*[-/年]\s*0?{number}(?!\d)(?:-01)?(?:\s*月)?"
                rf"|(?<![\d年/-])(?<!年\s)0?{number}\s*月)")
    if not isinstance(value, str) or not text:
        return None
    before = r"(?<![A-Za-z0-9.\-])" if re.match(r"[A-Za-z0-9]", text) else ""
    after = r"(?![A-Za-z0-9])" if re.search(r"[A-Za-z0-9]$", text) else ""
    return before + re.escape(text) + after


def _named(clause: str, rows: list[dict[str, Any]], text_columns: list[str]) -> list[dict[str, Any]]:
    """The rows' text values the clause mentions, longest first so that one name inside another is not read twice."""
    values = sorted({(column, row[column]) for row in rows for column in text_columns
                     if isinstance(row[column], str)}, key=lambda item: -len(item[1]))
    found, rest = [], clause
    for column, value in values:
        pattern = _label_pattern(value)
        if pattern and (match := re.search(pattern, rest)):
            found.append((match.start(), column, value))
            rest = re.sub(pattern, lambda hit: "\0" * len(hit[0]), rest)
    return [{"column": column, "value": value} for _, column, value in sorted(found, key=lambda item: item[0])]


def _columns(text: str, words: dict[str, str] | None, numeric: list[str]) -> list[str]:
    return [key for key, pattern in (words or {}).items() if key in numeric and re.search(pattern, text)]


def _holds(kind: str, names: list[dict[str, Any]], column: str, rows: list[dict[str, Any]],
           direction: str) -> bool:
    """Whether the named rows have that place in the whole table, or in the part some of the names describe."""
    by_column: dict[str, set[str]] = {}
    for name in names:
        by_column.setdefault(name["column"], set()).add(name["value"])
    columns = list(by_column)
    for size in range(len(columns)):
        for scope in combinations(columns, size):
            part = [row for row in rows if row[column] is not None
                    and all(row[key] in by_column[key] for key in scope)]
            levels = sorted({row[column] for row in part}, reverse=direction == "high")
            place = 1 if kind == "next" else 0
            if len(levels) <= place:
                continue
            right = [row for row in part if row[column] == levels[place]]
            rest = [key for key in columns if key not in scope]
            if kind == "next":  # "Next are A and B" lists the rest in order; only the first is second.
                first = next(name for name in names if name["column"] in rest)
                ok = any(row[first["column"]] == first["value"] for row in right)
            else:
                ok = all(any(row[key] == value for row in right) for key in rest for value in by_column[key])
            if ok:
                return True
    return False


def wrong_claims(answer: str, rows: list[dict[str, Any]], words: dict[str, str] | None = None) -> list[str]:
    """The clauses that call the wrong row highest, lowest or next."""
    if len(rows) < 2:
        return []
    keys = list(rows[0])
    text_columns = [key for key in keys if any(isinstance(row[key], str) for row in rows)]
    numeric = [key for key in keys if key not in text_columns and any(
        isinstance(row[key], (int, float)) and not isinstance(row[key], bool) for row in rows)]
    wrong = []
    answer = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", answer)
    for sentence in re.split(r"[。\n]", answer):
        columns: list[str] = []
        direction = "high"
        for part in re.split(r"[；;]", sentence):
            names: list[dict[str, Any]] = []  # A new part may keep the column, but names its own row.
            for clause in re.split(r"[，,、]|(?<![高低多少大小長短])[：:]", part):
                own = _named(clause, rows, text_columns)
                # "較 2 月增加" names what the row is compared with, not the row.
                names = [] if "較" in clause and own else own or names
                claims = list(CLAIM.finditer(clause))
                kinds = {match.lastgroup for match in claims}
                if len(kinds) != 1 or not names or NOT_ONE_ROW.search(clause):
                    continue
                # "3 月較 2 月增加，為最高" and "最低為 0 件" do not say which row they are about.
                if not own and (len({name["column"] for name in names}) < len(names)
                                or re.search(rf"(?:{HIGH}|{LOW})\s*[為是]\s*-?\d", clause)):
                    continue
                kind = kinds.pop()
                falling = kind != "next" and FALL.search(clause) and not re.search("[高低多少]", claims[0][0])
                if falling and kind == "low":
                    continue  # "The smallest fall" is about the falling rows only.
                direction = "low" if falling else direction if kind == "next" else kind
                kind = direction if kind != "next" else kind
                columns = (_columns(clause[:claims[0].start()], words, numeric)
                           or _columns(clause[claims[0].end():], words, numeric) or columns)
                about = columns or numeric
                held = [_holds(kind, names, column, rows, direction) for column in about]
                if held and not (all(held) if columns else any(held)):
                    wrong.append(clause.strip(" -"))
    return list(dict.fromkeys(wrong))
