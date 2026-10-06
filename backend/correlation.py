"""Shared correlation scope rules for planning and execution."""

from backend.models import DatasetProfile


def default_correlation_columns(profile: DatasetProfile, include_identifiers: bool = False) -> list[str]:
    return [column.name for column in profile.columns
            if column.dtype == "number" and (include_identifiers or column.role != "identifier")]


def correlation_scope_notes(profile: DatasetProfile, selected: list[str]) -> list[str]:
    chosen = set(selected)
    identifiers = [c.name for c in profile.columns if c.name not in chosen and c.role == "identifier"]
    nonnumeric = [c.name for c in profile.columns
                  if c.name not in chosen and c.role != "identifier" and c.dtype != "number"]
    other = [c.name for c in profile.columns
             if c.name not in chosen and c.role != "identifier" and c.dtype == "number"]
    categories = [c.name for c in profile.columns if c.name in chosen and c.role == "category"]
    included_ids = [c.name for c in profile.columns if c.name in chosen and c.role == "identifier"]
    notes = []
    if identifiers:
        notes.append(f"未納入識別碼欄位：{', '.join(identifiers)}")
    if nonnumeric:
        notes.append(f"未納入非數值欄位：{', '.join(nonnumeric)}；未將文字或日期自動編碼為數值。")
    if other:
        notes.append(f"未列入本次分析範圍的其他數值欄位：{', '.join(other)}")
    if categories:
        notes.append(f"已納入標記為類別的數值欄位：{', '.join(categories)}；若數值代表類別編碼，"
                     "Pearson 反映目前編碼的線性關係，不能直接視為類別間的關聯強弱。")
    if included_ids:
        notes.append(f"本次包含識別碼：{', '.join(included_ids)}；編號的相關性通常不具分析意義。")
    return notes
