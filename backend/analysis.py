import json
import uuid
from collections import OrderedDict
from itertools import combinations
from typing import Any

import pandas as pd
import plotly.express as px

from backend.config import DATA_DIR
from backend.correlation import correlation_scope_notes, default_correlation_columns
from backend.dates import ambiguous_example
from backend.metrics import record, timer
from backend.models import AnalysisPlan, ChartResult, ChartSpec, DatasetProfile, FilterSpec
from backend.storage import records

_chart_cache: OrderedDict[str, tuple[ChartResult, list[str]]] = OrderedDict()
_CACHE_SIZE = 32


def _filter(frame: pd.DataFrame, spec: FilterSpec) -> pd.DataFrame:
    if spec.column not in frame:
        raise ValueError(f"找不到篩選欄位：{spec.column}")
    series = frame[spec.column]
    if spec.op == "contains":
        mask = series.astype("string").str.contains(spec.value, case=False, regex=False, na=False)
    else:
        value: Any = spec.value
        if pd.api.types.is_numeric_dtype(series):
            value = float(value)
        elif pd.api.types.is_datetime64_any_dtype(series):
            value = pd.Timestamp(value)
        ops = {
            "eq": lambda a, b: a == b,
            "ne": lambda a, b: a != b,
            "gt": lambda a, b: a > b,
            "ge": lambda a, b: a >= b,
            "lt": lambda a, b: a < b,
            "le": lambda a, b: a <= b,
        }
        mask = ops[spec.op](series, value).fillna(False)
    return frame.loc[mask]


def parse_dates(series: pd.Series) -> tuple[pd.Series, int]:
    """Try stored date values without requiring a pre-converted dataset column."""
    if pd.api.types.is_datetime64_any_dtype(series):
        parsed = pd.to_datetime(series, errors="coerce")
        present = series.notna()
    else:
        text = series.astype("string").str.strip()
        present = text.notna() & text.ne("")
        parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
        quarters = text.str.fullmatch(r"\d{4}Q[1-4]", case=False, na=False)
        if quarters.any():
            values = pd.PeriodIndex(text.loc[quarters].str.upper(), freq="Q").to_timestamp()
            parsed.loc[quarters] = values.to_numpy()
        if example := ambiguous_example(text):
            raise ValueError(f"{series.name} 日期順序有歧義，例如 {example}；請在 cast 明列 format")
        remaining = present & ~quarters
        if remaining.any():
            parsed.loc[remaining] = pd.to_datetime(
                text.loc[remaining], errors="coerce", format="mixed").to_numpy()
    if not present.any():
        raise ValueError("時間欄位沒有可轉換的非空值")
    invalid = present & parsed.isna()
    if parsed.notna().sum() == 0:
        samples = "、".join(str(value) for value in series.loc[invalid].drop_duplicates().head(3))
        raise ValueError(f"時間欄位無法轉成日期；無法解析的值例如：{samples}")
    return parsed, int(invalid.sum())


def _date_bucket(series: pd.Series, grain: str) -> pd.Series:
    values, _ = parse_dates(series)
    periods = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}
    return values.dt.to_period(periods[grain]).dt.start_time


def _prepare(frame: pd.DataFrame, spec: ChartSpec) -> tuple[pd.DataFrame, list[str]]:
    if spec.chart_type == "heatmap":
        raise ValueError("相關矩陣需使用專屬的繪圖流程")
    if spec.series and spec.chart_type not in ("bar", "line", "pivot"):
        raise ValueError("第二分組欄位只支援長條、折線或交叉表熱圖")
    if spec.chart_type == "pivot" and not spec.series:
        raise ValueError("交叉表熱圖需要第二分組欄位")
    if spec.series and spec.series == spec.x:
        raise ValueError("兩個分組欄位不能相同")
    if spec.series and (spec.aggregation == "none" or spec.transform != "none"):
        raise ValueError("雙維度比較需要彙總指標，暫不支援轉換比例")
    if spec.transform == "rate" and (
        spec.aggregation != "count" or spec.y or not spec.rate_filter
        or spec.chart_type not in ("bar", "line")
    ):
        raise ValueError("條件比例需使用 count、rate_filter 與長條或折線圖")
    if not spec.x:
        raise ValueError("此圖表需要 X 欄位")
    required = [spec.x] + ([spec.series] if spec.series else []) + ([spec.y] if spec.y else [])
    for col in required:
        if col not in frame:
            raise ValueError(f"找不到欄位：{col}")
    if spec.chart_type in ("scatter", "box") and not spec.y:
        raise ValueError("此圖表需要 X 與 Y 欄位")
    if spec.chart_type in ("line", "bar") and not spec.y and spec.aggregation != "count":
        raise ValueError("折線圖或長條圖需提供 Y 欄位或使用筆數")
    if spec.chart_type == "pie" and not spec.y and spec.aggregation != "count":
        raise ValueError("圓餅圖需提供數值欄位或使用筆數")
    if spec.chart_type == "pie" and spec.y and not pd.api.types.is_numeric_dtype(frame[spec.y]):
        raise ValueError("圓餅圖的 Y 欄位必須是數值")
    if spec.aggregation in ("sum", "mean", "median") and (
        not spec.y or not pd.api.types.is_numeric_dtype(frame[spec.y])
    ):
        raise ValueError("加總、平均與中位數需要數值 Y 欄位")
    working = frame.copy()
    for filt in spec.filters:
        working = _filter(working, filt)
    limitations: list[str] = []
    if spec.date_grain:
        converted, invalid = parse_dates(working[spec.x])
        periods = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}
        working[spec.x] = converted.dt.to_period(periods[spec.date_grain]).dt.start_time
        if invalid:
            limitations.append(f"{spec.x} 有 {invalid} 筆非空值無法轉成日期，已排除")
    before = len(working)
    working = working.dropna(subset=required)
    if before != len(working):
        limitations.append(f"圖表排除 {before - len(working)} 筆必要欄位缺值資料")
    if working.empty:
        raise ValueError("篩選後沒有可分析的資料")
    top_categories = None
    if spec.series and spec.top_n:
        if spec.aggregation == "count":
            ranking = working.groupby(spec.x, dropna=False).size()
        else:
            ranking = working.groupby(spec.x, dropna=False)[spec.y].agg(spec.aggregation)
        top_categories = ranking.nlargest(spec.top_n).index
    if spec.transform == "rate":
        totals = working.groupby(spec.x, dropna=False).size().reset_index(name="total_count")
        matches = _filter(working, spec.rate_filter)
        matching_counts = matches.groupby(spec.x, dropna=False).size().reset_index(name="matching_count")
        working = totals.merge(matching_counts, on=spec.x, how="left")
        working["matching_count"] = working["matching_count"].fillna(0).astype(int)
        working["rate_percent"] = working["matching_count"] / working["total_count"] * 100
    elif spec.aggregation != "none":
        groups = [spec.x] + ([spec.series] if spec.series else [])
        if spec.aggregation == "count":
            working = working.groupby(groups, dropna=False).size().reset_index(name="count")
        else:
            working = working.groupby(groups, dropna=False)[spec.y].agg(spec.aggregation).reset_index()
    if spec.transform in ("share", "growth"):
        metric = "count" if spec.aggregation == "count" else spec.y
        if not metric or metric not in working or not pd.api.types.is_numeric_dtype(working[metric]):
            raise ValueError("占比或成長率需要數值指標")
        if spec.transform == "share":
            total = working[metric].sum()
            if total == 0:
                raise ValueError("總和為零，無法計算占比")
            working[metric] = working[metric] / total * 100
        else:
            working = working.sort_values(spec.x)
            working[metric] = working[metric].pct_change(fill_method=None) * 100
            working[metric] = working[metric].replace([float("inf"), float("-inf")], float("nan"))
            working = working.dropna(subset=[metric])
            limitations.append("成長率以排序後相鄰期間計算，首期與分母為零的期間不顯示")
            if working.empty:
                raise ValueError("無法從資料計算成長率")
    if top_categories is not None:
        working = working[working[spec.x].isin(top_categories)]
    elif spec.top_n:
        metric = "rate_percent" if spec.transform == "rate" else ("count" if spec.aggregation == "count" else spec.y)
        if metric and metric in working:
            working = working.nlargest(spec.top_n, metric)
        else:
            working = working.head(spec.top_n)
    if spec.chart_type == "scatter" and len(working) > 5000:
        working = working.sample(n=5000, random_state=42)
        limitations.append("散點圖從有效資料固定抽樣 5,000 筆；圖表摘要依顯示資料計算")
    return working, limitations


def _indicator_distribution_data(frame: pd.DataFrame, spec: ChartSpec) -> tuple[pd.DataFrame, int, list[str]]:
    """Unpivot wide 0/1 indicator columns and count positive events by group."""
    if (not spec.x or not spec.columns or spec.y or spec.series
            or spec.aggregation != "sum" or spec.transform != "none"):
        raise ValueError("二元指標交叉分布需要 X 分組欄位、多個 0/1 欄位與 sum 計數")
    if spec.chart_type not in ("bar", "pivot"):
        raise ValueError("二元指標交叉分布只支援長條圖或交叉表")
    if spec.date_grain or spec.top_n or spec.rate_filter:
        raise ValueError("二元指標交叉分布不支援時間彙總、排名或條件比例")
    required = [spec.x, *spec.columns]
    missing = [column for column in required if column not in frame]
    if missing:
        raise ValueError(f"找不到欄位：{', '.join(missing)}")
    invalid = [column for column in spec.columns
               if not pd.api.types.is_numeric_dtype(frame[column])]
    if invalid:
        raise ValueError(f"二元指標欄位必須是 0/1 數值：{', '.join(invalid)}")
    working = frame.copy()
    for filt in spec.filters:
        working = _filter(working, filt)
    if working.empty:
        raise ValueError("篩選後沒有可分析的資料")
    source_rows = len(working)
    limitations: list[str] = []
    missing_groups = int(working[spec.x].isna().sum())
    if missing_groups:
        working = working.dropna(subset=[spec.x])
        limitations.append(f"圖表排除 {missing_groups} 筆分組欄位缺值資料")
    values = working[spec.columns].stack().dropna()
    if not set(values.unique()).issubset({0, 1}):
        raise ValueError("二元指標欄位必須只包含 0/1")
    missing_flags = int(working[spec.columns].isna().sum().sum())
    if missing_flags:
        limitations.append(f"二元指標計數忽略 {missing_flags} 個缺值")
    melted = working.melt(id_vars=[spec.x], value_vars=spec.columns,
                          var_name="indicator", value_name="flag")
    data = (melted.groupby([spec.x, "indicator"], dropna=False, sort=False)["flag"]
            .sum(min_count=1).reset_index(name="count"))
    data["indicator"] = pd.Categorical(data["indicator"], categories=spec.columns, ordered=True)
    data = data.sort_values([spec.x, "indicator"]).reset_index(drop=True)
    if data.empty or not data["count"].notna().any():
        raise ValueError("篩選後沒有可分析的資料")
    limitations.append("同一資料列若有多個指標為 1，會分別計入各類型；合計為事件數而非不重複資料列數")
    return data, source_rows, limitations


def _correlation_data(frame: pd.DataFrame, spec: ChartSpec,
                      profile: DatasetProfile | None = None) -> tuple:
    if spec.x or spec.y or spec.series:
        raise ValueError("相關矩陣不使用 X/Y 或第二分組欄位；雙維度熱圖請使用 pivot")
    if spec.aggregation != "none" or spec.transform != "none":
        raise ValueError("相關矩陣不能先彙總或轉換欄位")
    working = frame
    for filt in spec.filters:
        working = _filter(working, filt)
    if working.empty:
        raise ValueError("篩選後沒有可分析的資料")
    selected = (spec.columns if spec.columns else
                default_correlation_columns(profile) if profile else
                list(working.select_dtypes(include="number").columns))
    missing = [name for name in selected if name not in working]
    if missing:
        raise ValueError(f"找不到相關矩陣欄位：{', '.join(missing)}")
    numeric = working[selected]
    invalid = [name for name in numeric if not pd.api.types.is_numeric_dtype(numeric[name])]
    if invalid:
        raise ValueError(f"相關矩陣只接受數值欄位：{', '.join(invalid)}")
    excluded = [name for name in numeric if numeric[name].nunique(dropna=True) < 2]
    numeric = numeric.drop(columns=excluded)
    if numeric.shape[1] < 2:
        raise ValueError("相關矩陣至少需要兩個有變化的數值欄位")
    matrix = numeric.corr(method="pearson")
    pairs = [(left, right, float(matrix.loc[left, right]))
             for left, right in combinations(matrix.columns, 2)
             if pd.notna(matrix.loc[left, right])]
    if not pairs:
        raise ValueError("數值欄位之間沒有足夠的共同有效資料來計算相關性")
    return working, numeric, excluded, matrix, pairs


def validate_chart_data(frame: pd.DataFrame, spec: ChartSpec, profile: DatasetProfile) -> None:
    """Check actual data without rendering, exporting, or populating the chart cache."""
    if spec.reshape == "binary_indicators":
        _indicator_distribution_data(frame, spec)
    elif spec.chart_type == "heatmap":
        _correlation_data(frame, spec, profile)
    else:
        _prepare(frame, spec)


def _render_correlation_chart(frame: pd.DataFrame, spec: ChartSpec,
                              profile: DatasetProfile | None = None) -> tuple[ChartResult, list[str]]:
    working, numeric, excluded, matrix, pairs = _correlation_data(frame, spec, profile)
    fig = px.imshow(matrix, text_auto=".2f", zmin=-1, zmax=1,
                    color_continuous_scale="RdBu_r", title=spec.title)
    fig.update_layout(template="plotly_white", margin={"l": 70, "r": 30, "t": 60, "b": 70})
    table = matrix.reset_index().rename(columns={"index": "column"})
    summary: dict[str, Any] = {"rows": len(matrix), "source_rows": len(frame),
                               "filtered_rows": len(working),
                               "numeric_columns": list(matrix.columns), "pair_count": len(pairs)}
    positive = [pair for pair in pairs if pair[2] > 0]
    negative = [pair for pair in pairs if pair[2] < 0]
    if positive:
        left, right, value = max(positive, key=lambda pair: pair[2])
        summary["strongest_positive"] = {"columns": [left, right], "value": value}
    if negative:
        left, right, value = min(negative, key=lambda pair: pair[2])
        summary["strongest_negative"] = {"columns": [left, right], "value": value}
    limitations = []
    if excluded:
        limitations.append(f"未納入無法計算相關性的常數或全空欄位：{', '.join(excluded)}")
    if profile:
        limitations.extend(correlation_scope_notes(profile, spec.columns or default_correlation_columns(profile)))
    if numeric.isna().any().any():
        limitations.append("有缺值時，各欄位配對使用兩者皆有值的資料計算相關係數")
    if len(pairs) < len(matrix) * (len(matrix) - 1) // 2:
        limitations.append("部分欄位配對的共同有效資料不足，熱圖空白格表示無法計算")
    chart_id = uuid.uuid4().hex
    table.to_csv(DATA_DIR / f"chart-{chart_id}.csv", index=False, encoding="utf-8-sig")
    return ChartResult(id=chart_id, title=spec.title, figure=json.loads(fig.to_json()),
                       table=records(table), summary=summary), limitations


def _render_indicator_distribution(frame: pd.DataFrame, spec: ChartSpec) -> tuple[ChartResult, list[str]]:
    data, source_rows, limitations = _indicator_distribution_data(frame, spec)
    if spec.chart_type == "pivot":
        table = (data.pivot(index=spec.x, columns="indicator", values="count")
                 .reindex(columns=spec.columns).fillna(0).reset_index())
        matrix = table.set_index(spec.x)
        fig = px.imshow(matrix, text_auto=True, title=spec.title,
                        color_continuous_scale="Viridis")
    else:
        table = data
        fig = px.bar(data, x=spec.x, y="count", color="indicator", title=spec.title,
                     barmode=spec.bar_mode, labels={"indicator": "類型", "count": "發生件數"})
    fig.update_layout(template="plotly_white", margin={"l": 70, "r": 30, "t": 60, "b": 70})
    leader = data.loc[data["count"].idxmax()]
    summary = {
        "rows": len(table), "source_rows": len(frame), "filtered_rows": source_rows,
        "indicator_columns": list(spec.columns), "event_count": float(data["count"].sum()),
        "highest": {"category": str(leader[spec.x]), "indicator": str(leader["indicator"]),
                    "value": float(leader["count"])},
    }
    chart_id = uuid.uuid4().hex
    table.to_csv(DATA_DIR / f"chart-{chart_id}.csv", index=False, encoding="utf-8-sig")
    return ChartResult(id=chart_id, title=spec.title, figure=json.loads(fig.to_json()),
                       table=records(table, 200), summary=summary), limitations


def render_chart(frame: pd.DataFrame, spec: ChartSpec,
                 profile: DatasetProfile | None = None) -> tuple[ChartResult, list[str]]:
    if spec.reshape == "binary_indicators":
        return _render_indicator_distribution(frame, spec)
    if spec.chart_type == "heatmap":
        return _render_correlation_chart(frame, spec, profile)
    data, limitations = _prepare(frame, spec)
    x = spec.x
    y = "rate_percent" if spec.transform == "rate" else ("count" if spec.aggregation == "count" else spec.y)
    common = {"title": spec.title}
    if spec.chart_type == "pivot":
        matrix = data.pivot(index=x, columns=spec.series, values=y)
        if spec.aggregation in ("count", "sum"):
            matrix = matrix.fillna(0)
        fig = px.imshow(matrix, text_auto=True, title=spec.title, color_continuous_scale="Viridis")
        fig.update_layout(template="plotly_white", margin={"l": 70, "r": 30, "t": 60, "b": 70})
        table = matrix.reset_index()
        chart_id = uuid.uuid4().hex
        table.to_csv(DATA_DIR / f"chart-{chart_id}.csv", index=False, encoding="utf-8-sig")
        leader = data.loc[data[y].idxmax()]
        summary = {"rows": len(table), "source_rows": len(frame), "series_count": len(matrix.columns),
                   "highest": {"category": str(leader[x]), "series": str(leader[spec.series]),
                               "value": float(leader[y])}}
        if spec.aggregation in ("sum", "count"):
            summary["total"] = float(data[y].sum())
        return ChartResult(id=chart_id, title=spec.title, figure=json.loads(fig.to_json()),
                           table=records(table), summary=summary), limitations
    if spec.chart_type == "line":
        data = data.sort_values(x)
        fig = px.line(data, x=x, y=y, color=spec.series, markers=True, **common)
    elif spec.chart_type == "bar":
        fig = px.bar(data, x=x, y=y, color=spec.series,
                     barmode=spec.bar_mode if spec.series else "relative", **common)
    elif spec.chart_type == "scatter":
        fig = px.scatter(data, x=x, y=y, **common)
    elif spec.chart_type == "histogram":
        fig = px.histogram(data, x=x, **common)
    elif spec.chart_type == "box":
        fig = px.box(data, x=x, y=y, **common)
    elif spec.chart_type == "pie":
        fig = px.pie(data, names=x, values=y, **common)
    else:
        raise ValueError(f"不支援的圖表類型：{spec.chart_type}")
    fig.update_layout(template="plotly_white", margin={"l": 30, "r": 20, "t": 60, "b": 35})
    if spec.transform in ("share", "growth", "rate"):
        fig.update_yaxes(ticksuffix="%")
    summary: dict[str, Any] = {"rows": len(data), "source_rows": len(frame)}
    if y and y in data and pd.api.types.is_numeric_dtype(data[y]):
        if spec.transform == "none" and spec.aggregation in ("sum", "count", "none"):
            summary["total"] = float(data[y].sum())
        summary.update(mean=float(data[y].mean()), min=float(data[y].min()),
                       max=float(data[y].max()))
        if spec.aggregation != "none" and len(data):
            leader = data.loc[data[y].idxmax()]
            summary["highest"] = {"category": str(leader[x]), "value": float(leader[y])}
            if spec.series:
                summary["highest"]["series"] = str(leader[spec.series])
    figure = json.loads(fig.to_json())
    chart_id = uuid.uuid4().hex
    data.to_csv(DATA_DIR / f"chart-{chart_id}.csv", index=False, encoding="utf-8-sig")
    return ChartResult(id=chart_id, title=spec.title, figure=figure,
                       table=records(data, 200), summary=summary), limitations


def execute_plan(frame: pd.DataFrame, plan: AnalysisPlan,
                 dataset_id: str | None = None,
                 profile: DatasetProfile | None = None) -> tuple[list[ChartResult], list[str]]:
    charts: list[ChartResult] = []
    limitations: list[str] = []
    for spec in plan.charts:
        key = f"{dataset_id}:{plan.dataset_version}:{spec.model_dump_json()}" if dataset_id else None
        if key is not None and key in _chart_cache:
            result, notes = _chart_cache[key]
            _chart_cache.move_to_end(key)
            record("chart_cache_hit", 0)
        else:
            with timer("chart_render"):
                result, notes = render_chart(frame, spec, profile)
            if key is not None:
                _chart_cache[key] = (result, notes)
                if len(_chart_cache) > _CACHE_SIZE:
                    _chart_cache.popitem(last=False)
        charts.append(result)
        limitations.extend(notes)
    return charts, sorted(set(limitations))
