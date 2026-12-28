"""Unit conversions the program works out itself.

A planner names the two units; it does not write the factor. Written by hand, 仟元 to 億元 came
out ten times too large, and neither review noticed.
"""
import math
import re
from fractions import Fraction
from typing import Any

SCALES = {"十": 10, "百": 10**2, "佰": 10**2, "千": 10**3, "仟": 10**3, "萬": 10**4, "十萬": 10**5,
          "百萬": 10**6, "佰萬": 10**6, "千萬": 10**7, "仟萬": 10**7, "億": 10**8, "十億": 10**9,
          "百億": 10**10, "千億": 10**11, "仟億": 10**11, "兆": 10**12}
MEASURES = {name: (kind, Fraction(size)) for kind, sizes in {
    "重量": {("公克", "克", "g"): 1, ("公斤", "千克", "kg"): 1000, ("公噸", "噸", "t"): 10**6},
    "長度": {("公釐", "毫米", "mm"): 1, ("公分", "釐米", "cm"): 10, ("公尺", "米", "m"): 1000,
           ("公里", "千米", "km"): 10**6},
    "時間": {("秒", "秒鐘"): 1, ("分鐘",): 60, ("小時", "鐘頭"): 3600, ("天", "日"): 86400},
    "面積": {("平方公尺", "平方米"): 1, ("公頃",): 10**4, ("平方公里",): 10**6},
    "容量": {("毫升", "ml"): 1, ("公升", "升", "l"): 1000},
    "股數": {("股",): 1, ("張",): 1000},
}.items() for names, size in sizes.items() for name in names}
CURRENCY = re.compile(r"^(新臺幣|新台幣|臺幣|台幣|NT\$|TWD)\s*(?=.*元$)", re.IGNORECASE)


def _single(name: str) -> tuple[str, Fraction]:
    name = CURRENCY.sub("", name.strip()).strip()
    if name.lower() in MEASURES:
        return MEASURES[name.lower()]
    for length in (2, 1):
        scale, noun = SCALES.get(name[:length]), name[length:].strip()
        if scale and noun:
            kind, size = MEASURES.get(noun.lower(), (noun, Fraction(1)))
            return kind, size * scale
    return name, Fraction(1)


def parse_unit(name: str) -> tuple[tuple[str, ...], Fraction]:
    """What a unit measures and its size, e.g. 仟元 -> ("元",), 1000. 元/公斤 is a price per weight."""
    parts = [_single(part) for part in re.split(r"[/／]", name)]
    if not all(kind for kind, _ in parts):
        raise ValueError(f"看不懂單位「{name}」")
    size = parts[0][1]
    for _, below in parts[1:]:
        size /= below
    return tuple(kind for kind, _ in parts), size


def factor(from_unit: str, to_unit: str) -> Fraction:
    """Multiply a value in from_unit by this to get to_unit."""
    (kind, size), (target, target_size) = parse_unit(from_unit), parse_unit(to_unit)
    if kind != target:
        raise ValueError(f"不能把「{from_unit}」直接換成「{to_unit}」；兩者不是同一種單位。"
                         "若需求已給定倍數，請用該倍數乘除")
    return size / target_size


def describe(from_unit: str, to_unit: str) -> str:
    ratio = factor(from_unit, to_unit)
    if ratio == 1:
        return f"單位換算：{from_unit}與{to_unit}大小相同，數值不變"
    how = (f"除以 {ratio.denominator:,}" if ratio.numerator == 1 else f"乘以 {ratio.numerator:,}"
           if ratio.denominator == 1 else f"乘以 {ratio.numerator:,} 再除以 {ratio.denominator:,}")
    return f"單位換算：{from_unit}換成{to_unit}，{how}"


def same_scale(left: str, right: str) -> bool:
    """False only when both measure the same thing at a different size, such as 仟元 and 萬元."""
    try:
        (kind, size), (other, other_size) = parse_unit(left), parse_unit(right)
    except ValueError:  # users describe units in free text
        return True
    return kind != other or size == other_size


def _power_of_ten(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0 or math.isinf(value):
        return None
    power = round(abs(math.log10(value)))
    return 10**power if power >= 3 and math.isclose(max(value, 1 / value), 10**power, rel_tol=1e-9) else None


def _stated(text: str) -> set[float]:
    """Numbers the user wrote, including 每十萬 and 1 萬."""
    found = {float(digits.replace(",", "")) * SCALES.get(scale, 1)
             for digits, scale in re.findall(r"(\d[\d,]*(?:\.\d+)?)\s*([十百千]?[萬億]|千)?", text)}
    return found | {float(SCALES[scale]) for scale in re.findall(r"[每一]\s*([十百千]?[萬億]|千)", text)}


def _is_literal(expr: dict[str, Any]) -> bool:
    return expr.get("op") == "literal"


def _is_ratio(expr: dict[str, Any]) -> bool:
    return (expr.get("op") == "divide" and not _is_literal(expr["args"][1])) or any(
        _is_ratio(child) for child in expr.get("args") or [])


def _written_factors(expr: dict[str, Any], per: bool = False) -> set[int]:
    """Powers of ten that scale a value. `per` is below a division line, as in cases / (people / 100000)."""
    args = expr.get("args") or []
    found: set[int] = set()
    if expr.get("op") in ("multiply", "divide") and not per:
        for index, item in enumerate(args):
            other = args[1 - index]
            if _is_literal(item) and not _is_literal(other) and not _is_ratio(other) and (
                    expr["op"] == "multiply" or index == 1):
                found |= {_power_of_ten(item.get("value"))} - {None}
    for index, item in enumerate(args):
        found |= _written_factors(item, per or (expr.get("op") == "divide" and index == 1))
    return found


def check_written_factors(workflow, intent) -> None:
    """Refuse a conversion factor the planner wrote, unless the user gave that number."""
    stated = _stated("\n".join(text for item in intent.requirements
                               for text in (item.question, *getattr(item, "evidence_quotes", []))))
    for step in workflow.steps:
        if step.tool != "derive":
            continue
        for name, expr in step.parameters["columns"].items():
            written = sorted(value for value in _written_factors(expr) if value not in stated)
            if written:
                raise ValueError(
                    f"步驟 {step.id} 的 {name} 自行乘除了 {written[0]:,}。單位換算請用 "
                    '{"op":"convert_unit","args":[數值],"from_unit":"仟元","to_unit":"億元"} 這種寫法，'
                    "倍數由程式計算。若是每 N 人這類比率，請寫成 分子 / 分母 * N")
