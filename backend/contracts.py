"""Validate statistical meaning and compile domain-independent dataframe operations."""
import json
import operator
import re
from functools import reduce
from typing import Annotated, Literal

import pandas as pd
from pydantic import Field, create_model

from backend.analysis import parse_dates
from backend.models import (
    CONTRACT_TYPES,
    AnalysisIntent,
    AnalysisRequirement,
    ContractDraft,
    FilterSpec,
    NumericBinning,
    SourceJoin,
    ToolWorkflow,
)
from backend.workflow import BucketParams


class ContractError(ValueError):
    def __init__(self, code, message, *, stage="intent", requirement_id=None):
        self.code, self.stage, self.requirement_id = code, stage, requirement_id
        super().__init__(message)

    def diagnostic(self):
        return {"code": self.code, "message": str(self), "stage": self.stage,
                "requirement_id": self.requirement_id}


def constrained_draft_schema(frames):
    """Bind references in the model's JSON schema, before it can invent prose handles."""
    join_ids = tuple(f"join_{index}" for index in range(1, 7)) if len(frames) > 1 else ()
    source_ref = Literal[tuple(frames) + join_ids]
    column_ref = Literal[tuple(dict.fromkeys(column for frame in frames.values() for column in frame.columns))]
    population = create_model("PopulationFilter", __base__=FilterSpec, column=(column_ref, ...))
    bucket = create_model("NumericBinning", __base__=NumericBinning, column=(column_ref, ...))
    bound_contracts = []
    for contract_type in CONTRACT_TYPES:
        fields = {
            "source": (source_ref, Field(
                description="只能引用data的来源代號或已定義join代號，不能填檔名或資料描述")),
            "population": (list[population], Field(default_factory=list)),
        }
        if "measures" in contract_type.model_fields:
            fields["measures"] = (list[column_ref], Field(default_factory=list, max_length=30))
        if "events" in contract_type.model_fields:
            fields["events"] = (list[column_ref], Field(default_factory=list, max_length=30))
        if "group_by" in contract_type.model_fields:
            limit = contract_type.model_fields["group_by"].metadata[0].max_length
            fields["group_by"] = (list[column_ref], Field(default_factory=list, max_length=limit))
        if "share_within" in contract_type.model_fields:
            fields["share_within"] = (list[column_ref], Field(default_factory=list, max_length=2))
        if "date_column" in contract_type.model_fields:
            fields["date_column"] = (column_ref | None, None)
        if "binning" in contract_type.model_fields:
            fields["binning"] = (bucket | None, None)
        bound_contracts.append(create_model(
            f"Bound{contract_type.__name__}", __base__=contract_type, **fields))
    task = Annotated[reduce(operator.or_, bound_contracts), Field(discriminator="operation")]
    join = create_model("SourceJoin", __base__=SourceJoin,
        id=(Literal[join_ids] if join_ids else Literal["unused_join"], ...),
        left=(source_ref, ...), right=(source_ref, ...),
        left_on=(list[column_ref], Field(min_length=1)), right_on=(list[column_ref], Field(min_length=1)))
    return create_model("ContractDraft", __base__=ContractDraft,
        contracts=(list[task], Field(default_factory=list, max_length=12)),
        joins=(list[join], Field(default_factory=list, max_length=6 if join_ids else 0)))


def request_context(prompt):
    marker = "修改紀錄（依時間順序，後面的要求優先）："
    if marker not in prompt:
        return {"original": prompt, "revisions": []}
    root, revisions = prompt.split(marker, 1)
    return {"original": root.removeprefix("原始需求：").strip(),
            "revisions": [re.sub(r"^\d+\.\s*", "", line.strip())
                          for line in revisions.splitlines() if line.strip()]}


def contract_intent(draft):
    kinds = {"event_rate": "indicator_distribution", "conditional_distribution": "distribution",
             "distribution": "distribution", "relationship": "relationship",
             "aggregate": "comparison", "correlation": "correlation", "unsupported": "unsupported"}
    return AnalysisIntent(goal=draft.goal, selection_mode=draft.selection_mode, contracts=draft.contracts, joins=draft.joins,
        assumptions=draft.assumptions, data_limitations=draft.limitations, requirements=[
            AnalysisRequirement(id=c.id, question=c.question, kind=kinds[c.operation],
                dimensions=getattr(c, "group_by", []), measures=list(dict.fromkeys(
                    getattr(c, "measures", []) + getattr(c, "events", []))),
                aggregation=c.aggregation if c.operation == "aggregate" else
                            "count" if c.operation == "event_rate" else "none",
                transform="rate" if c.operation == "event_rate" else getattr(c, "transform", "none"),
                filters=c.population, requested_presentation=getattr(c, "presentation", None))
            for c in draft.contracts])


def semantic_contract(task):
    """Return the operation-specific contract shown to reviewers."""
    result = task.model_dump()
    if not getattr(task, "presentation", None):
        result.pop("presentation", None)
        result.pop("presentation_quote", None)
    if getattr(task, "group_missing_policy", "exclude") == "exclude":
        result.pop("group_missing_quote", None)
    result["population_definition"] = "全部來源原始資料列" if not task.population else "套用明列篩選後的原始資料列"
    if task.operation == "event_rate":
        result["denominator_definition"] = "各組各事件的原始有效觀測數；展開前計算，未知事件不當成零"
    return result


def validate_assessment(assessment, draft, request):
    text = "\n".join([request["original"], *request["revisions"]])
    tasks = {task.id: semantic_contract(task) for task in draft.contracts}
    tasks.update({join.id: join.model_dump() for join in draft.joins})
    for finding in assessment.findings:
        if finding.request_quote not in text:
            raise ContractError("review_evidence", "審核意見需引用真實使用者原文", stage="workflow")
        fields = tasks.get(finding.contract_id, {}) if finding.contract_id else {
            "goal": draft.goal, "contracts": draft.contracts, "joins": draft.joins}
        field = finding.field
        prefix = f"joins[{finding.contract_id}]." if finding.contract_id else ""
        if prefix and field.startswith(prefix):
            field = field.removeprefix(prefix)
        if field not in fields:
            raise ContractError("review_field", "審核意見引用了此分析沒有使用的欄位或方法", stage="workflow")
        if finding.needs_user_input and (not finding.clarification_question or not re.search(r"[?？]$", finding.clarification_question.strip())):
            raise ContractError("review_question", "需要使用者補充時必須提出簡短具體問題，不能回傳整段審核評語", stage="workflow")


def validate_contracts(draft: ContractDraft, frames, request, profiles=None):
    if draft.clarification:
        if draft.contracts:
            raise ContractError("conflicting_response", "分析需求與必要補充問題須擇一")
        return
    if not draft.contracts:
        raise ContractError("empty_contract", "沒有可回答原問題的分析需求")
    user_text = "\n".join([request["original"], *request["revisions"]])
    metadata_text = "\n".join(text for profile in (profiles or {}).values()
                              for text in [profile.description, *(column.description for column in profile.columns)])
    if len({c.id for c in draft.contracts}) != len(draft.contracts):
        raise ContractError("duplicate_id", "需求識別碼不可重複")
    schemas = {name: {col: (name, col) for col in frame.columns} for name, frame in frames.items()}
    for join in draft.joins:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,39}", join.id) or join.id in schemas:
            raise ContractError("join_id", "關聯表代號重複或無效")
        if join.left not in schemas or join.right not in schemas or len(join.left_on) != len(join.right_on):
            raise ContractError("join_sources", "合併來源、順序或左右鍵長度無效")
        left, right = schemas[join.left], schemas[join.right]
        if not set(join.left_on) <= left.keys() or not set(join.right_on) <= right.keys():
            raise ContractError("join_keys", "合併引用不存在的關聯欄位")
        evidence_corpus = user_text + "\n" + metadata_text
        quote = join.evidence_quote or ""
        key_names = list(dict.fromkeys(
            [name.split("::", 1)[-1] for name in [*join.left_on, *join.right_on]]))

        def mentions_key(name, evidence=quote):
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])",
                                      evidence, re.IGNORECASE))
            return name in evidence

        if (not quote or quote not in evidence_corpus
                or not all(mentions_key(name) for name in key_names)):
            raise ContractError("unconfirmed_join",
                f"請確認 {join.left} 的 {join.left_on} 是否對應 {join.right} 的 {join.right_on}；"
                "關聯依據必須來自使用者或欄位說明，並明確提及左右關聯鍵")
        for left_key, right_key in zip(join.left_on, join.right_on):
            left_source, left_col = left[left_key]
            right_source, right_col = right[right_key]
            if pd.api.types.is_numeric_dtype(frames[left_source][left_col]) != pd.api.types.is_numeric_dtype(frames[right_source][right_col]):
                raise ContractError("join_types", "關聯鍵型別不相容，請確認欄位意義及型別，不能自動轉換猜測")

        def duplicate_joinable_keys(mapping, keys):
            locations = [mapping[key] for key in keys]
            source_names = {source for source, _ in locations}
            if len(source_names) != 1:
                return False
            source = next(iter(source_names))
            columns = [column for _, column in locations]
            joinable = frames[source].dropna(subset=columns)
            return joinable.duplicated(columns).any()

        if duplicate_joinable_keys(right, join.right_on):
            raise ContractError("join_cardinality",
                f"{join.right} 的關聯鍵 {join.right_on} 含重複非空值，不符合 {join.cardinality}；"
                "請先指定去重、彙整或其他關聯規則")
        if join.cardinality == "one_to_one" and duplicate_joinable_keys(left, join.left_on):
            raise ContractError("join_cardinality",
                f"{join.left} 的關聯鍵 {join.left_on} 含重複非空值，不符合 one_to_one；"
                "請先指定去重、彙整或其他關聯規則")
        shared = {l for l, r in zip(join.left_on, join.right_on) if l == r}
        if (left.keys() & right.keys()) - shared:
            raise ContractError("join_collision", "跨來源合併有同名非鍵欄位，需使用來源限定名稱")
        schemas[join.id] = {**left, **right}
    for task in draft.contracts:
        def fail(code, message, requirement_id=task.id):
            raise ContractError(code, message, requirement_id=requirement_id)
        if task.source_quote.strip() not in user_text:
            fail("unsupported_requirement", "需求依據必須引用原問題或修改內容中的實際文字，不能引用模型自行產生的要求")
        if task.source not in schemas:
            fail("unknown_source", f"不存在的來源：{task.source}")
        if task.operation == "unsupported":
            continue
        measures = getattr(task, "measures", [])
        events = getattr(task, "events", [])
        group_by = getattr(task, "group_by", [])
        group_missing_policy = getattr(task, "group_missing_policy", "exclude")
        group_missing_quote = getattr(task, "group_missing_quote", None)
        binning = getattr(task, "binning", None)
        date_column = getattr(task, "date_column", None)
        share_within = getattr(task, "share_within", [])
        presentation = getattr(task, "presentation", None)
        presentation_quote = getattr(task, "presentation_quote", None)
        columns = schemas[task.source]
        inspect_rows = not task.population and task.source in frames
        referenced = (measures + events + group_by + [f.column for f in task.population]
                      + ([binning.column] if binning else []) + ([date_column] if date_column else [])
                      + share_within)
        if set(referenced) - columns.keys():
            fail("unknown_column", "不存在的欄位：" + "、".join(sorted(set(referenced) - columns.keys())))
        if len(set(events)) != len(events) or len(set(measures)) != len(measures):
            fail("duplicate_column", "事件或指標欄位不可重複")
        for name in measures + events:
            source, original = columns[name]
            series = frames[source][original]
            if not pd.api.types.is_numeric_dtype(series) and not (
                task.operation == "aggregate" and task.aggregation in ("count", "nunique")
                and name in measures
            ):
                fail("numeric_required", f"{name} 必須是數值；文字不會自動編碼")
            if inspect_rows and task.missing_policy == "error" and series.isna().any():
                fail("missing_policy", f"{name} 有缺值，與 error 缺值政策衝突；需明確選擇排除方式")
        if inspect_rows and task.missing_policy == "error":
            for name in group_by:
                source, original = columns[name]
                if frames[source][original].isna().any():
                    fail("missing_policy", f"分組欄位 {name} 有缺值，與 error 政策衝突")
        for name in events:
            source, original = columns[name]
            if inspect_rows and not frames[source][original].dropna().isin([0, 1]).all():
                fail("binary_event", f"{name} 不是 0/1 事件，需先釐清事件定義")
            if (inspect_rows and task.operation == "event_rate"
                    and task.denominator == "population_rows"
                    and frames[source][original].isna().any()):
                fail("unknown_event", "事件有未知值時不能把它視為未發生並使用全母體分母")
        if presentation and (not presentation_quote or presentation_quote not in user_text):
            fail("invented_presentation", "只有使用者明確指定圖型時才能填 presentation，並提供原文依據")
        if presentation_quote and not re.search(
            r"圖|表|chart|plot|bar|line|box|pivot", presentation_quote, re.IGNORECASE
        ):
            fail("invented_presentation", "圖型依據沒有明確的呈現要求")
        if group_missing_policy == "include":
            if not group_by:
                fail("group_missing_policy", "沒有分組欄位時不能要求保留未知分組")
            if (not group_missing_quote or group_missing_quote not in user_text
                    or not re.search(r"未知|缺失|空值|null|missing", group_missing_quote, re.IGNORECASE)):
                fail("invented_group_missing", "保留未知分組必須有使用者原文依據")
        elif group_missing_quote:
            fail("invented_group_missing", "排除未知分組時不應提供保留未知分組的原文依據")
        if task.operation in ("event_rate", "conditional_distribution") and not events:
            fail("missing_event", "事件分析必須指定事件欄位；分子定義不能只存在於問題文字中")
        if task.operation in ("conditional_distribution", "distribution") and not measures:
            fail("missing_measure", "條件分布需指定要比較的數值欄位")
        if task.operation == "conditional_distribution" and task.comparison == "both" and any(
            condition.column in events for condition in task.population
        ):
            fail("contradictory_population", "正負例比較的母體不能先篩掉其中一種事件狀態；事件條件需放在比較定義")
        if task.operation == "correlation" and len(set(measures + events)) < 2:
            fail("missing_contrast", "相關分析需指定至少兩個欄位，包含問題所指的比較對象")
        if task.operation == "relationship" and len(set(measures + events)) != 2:
            fail("paired_observations", "散點關係需兩個明確數值欄位，至多一個顏色分組")
        if binning:
            BucketParams.model_validate({**binning.model_dump(), "output": "bucket"})
            source, original = columns[binning.column]
            if not pd.api.types.is_numeric_dtype(frames[source][original]):
                fail("numeric_bucket", "分箱來源必須是數值")
        if task.operation == "aggregate" and task.aggregation != "count" and not measures:
            fail("missing_measure", "彙總方法需要數值指標")
        if getattr(task, "date_grain", None) and not date_column:
            fail("date_definition", "時間粒度需要指定日期欄位")
        if date_column:
            source, original = columns[date_column]
            try:
                parse_dates(frames[source][original])
            except ValueError as exc:
                fail("date_parse", f"{original}：{exc}")
        if task.operation == "aggregate" and task.transform == "growth" and not date_column:
            fail("growth_order", "成長率需明確日期欄位，不能猜測排序")
        if not set(share_within) <= set(group_by):
            fail("share_population", "占比分母分層必須來自已定義分組")
        if (task.operation == "aggregate" and task.top_n
                and (not task.ranking_quote or task.ranking_quote not in user_text)):
            fail("invented_ranking", "排名或抽樣需要使用者明確原文依據")
        if set(events + measures) & set(group_by):
            fail("conflicting_role", "同一欄位不能同時當分組鍵與受分析指標")


def compile_contracts(draft: ContractDraft, frames, profiles=None):
    """Compile contracts to immutable tables; identical computations share steps."""
    steps, outputs, cache = [], [], {}
    names = {col for frame in frames.values() for col in frame.columns}

    def fresh(base):
        while base in names:
            base += "_"
        names.add(base)
        return base

    def add(tool, source, params, purpose):
        inputs = source if isinstance(source, list) else [source]
        key = json.dumps([tool, inputs, params], sort_keys=True, ensure_ascii=False)
        if key in cache:
            return cache[key]
        number = len(steps) + 1
        ref = f"op_{number}"
        while ref in frames or any(step["id"] == ref for step in steps):
            number += 1
            ref = f"op_{number}"
        steps.append({"id": ref, "tool": tool, "inputs": inputs, "parameters": params, "purpose": purpose})
        cache[key] = ref
        return ref

    sources = {key: key for key in frames}
    for join in draft.joins:
        sources[join.id] = add("join", [sources[join.left], sources[join.right]],
            join.model_dump(include={"left_on", "right_on", "how", "cardinality"}),
            f"關聯來源 {join.left} 與 {join.right}；依據：{join.evidence}；{join.how}/{join.cardinality}")
    compiled = {}
    for task in draft.contracts:
        signature = semantic_contract(task)
        for field in ("id", "question", "source_quote", "presentation_quote", "group_missing_quote"):
            signature.pop(field, None)
        key = json.dumps(signature, sort_keys=True, ensure_ascii=False)
        if key in compiled:
            outputs[compiled[key]]["requirement_ids"].append(task.id)
            continue
        if task.operation == "unsupported":
            raise ContractError("missing_tool", f"目前工具無法完成：{task.question}", requirement_id=task.id)
        measures = getattr(task, "measures", [])
        events = getattr(task, "events", [])
        group_by = getattr(task, "group_by", [])
        group_missing_policy = getattr(task, "group_missing_policy", "exclude")
        binning = getattr(task, "binning", None)
        date_column = getattr(task, "date_column", None)
        date_grain = getattr(task, "date_grain", None)
        presentation = getattr(task, "presentation", None)
        allowed = {"aggregate": {"bar", "line", "pivot"}, "event_rate": {"bar", "line", "pivot"},
                   "distribution": {"box", "histogram"}, "relationship": {"scatter"},
                   "conditional_distribution": {"box"}, "correlation": {"pivot"}}
        if presentation and presentation not in allowed[task.operation]:
            raise ContractError("presentation_method", "明確指定的圖型與分析操作不相容，請確認要保留的分析意義", stage="presentation")
        source = sources[task.source]
        if task.population:
            source = add("filter", source, {"filters": [f.model_dump() for f in task.population]}, "套用原始母體限制")
        numeric = list(dict.fromkeys(events + ([] if task.operation == "aggregate"
            and task.aggregation in ("count", "nunique") else measures)))
        no_null = list(dict.fromkeys(events if task.operation == "event_rate"
                                     and task.denominator == "population_rows" else []))
        if task.missing_policy == "error":
            no_null = list(dict.fromkeys(
                no_null + measures + events
                + ([] if group_missing_policy == "include" else group_by)
                + ([date_column] if date_column else [])))
        if numeric or no_null or events:
            source = add("check_data", source, {"numeric": numeric, "binary": events,
                                                "no_null": no_null},
                         "在本次母體與合併結果核對數值、事件與缺值政策")
        group = list(group_by)
        date_group = date_column
        if date_column and date_grain:
            date_group = fresh("period")
            source = add("date_bucket", source, {"column": date_column, "grain": date_grain,
                                                  "output": date_group},
                         "依明確時間粒度建立期間，不補造缺少的期間")
            group = [date_group if name == date_column else name for name in group]
        if date_group:
            # Time is always the X axis; remaining dimensions become series/facets regardless
            # of the order used by the extracted contract.
            group = [date_group, *[name for name in group if name != date_group]]
        if binning:
            bucket = fresh("bucket")
            source = add("numeric_bucket", source, {**binning.model_dump(), "output": bucket},
                         f"依已確認的 {binning.method} 方法建立數值區間")
            group = [bucket if name == binning.column else name for name in group]
            if bucket not in group:
                group.append(bucket)
        if len(group) > 2:
            raise ContractError("capacity", "圖表至多支援兩個分組維度，請分拆需求", stage="presentation")
        # SQL null keys do not match. Unknown group labels are retained only with explicit evidence.
        if group and group_missing_policy == "exclude":
            source = add("drop_null", source, {"columns": group}, "排除未知分組，分子與分母使用相同母體")
        chart = {"title": task.question, "requirement_ids": [task.id]}
        if task.operation == "event_rate":
            if presentation == "pivot" and not group:
                raise ContractError("presentation_shape", "未分組的事件率只有一個維度，請指定交叉表的另一比較維度", stage="presentation")
            indicator, numerator, denominator, rate = [fresh(name) for name in ("event", "event_count", "valid_rows", "rate_percent")]
            summed = add("aggregate", source, {"by": group, "metrics": [
                {"column": name, "operation": "sum", "output": name} for name in events]}, "分別計算二元事件分子，不展開原始列")
            counted = add("aggregate", source, {"by": group, "metrics": [
                {"column": name, "operation": "count", "output": name} for name in events]}, "各事件有效原始觀測數作為分母；未知事件不當成零")
            left = add("melt", summed, {"id_vars": group, "value_vars": events,
                       "variable": indicator, "value": numerator}, "整理各事件分子")
            right = add("melt", counted, {"id_vars": group, "value_vars": events,
                        "variable": indicator, "value": denominator}, "整理各事件有效分母")
            joined = add("join", [left, right], {"on": [*group, indicator], "cardinality": "one_to_one"}, "按分組與事件對齊分子分母")
            result = add("arithmetic", joined, {"left": numerator, "right": denominator,
                         "operation": "divide", "scale": 100, "output": rate}, "事件分子÷有效原始觀測數×100；零分母保留未知")
            chart.update(source=result, chart_type=presentation or "bar", x=group[0] if group else indicator,
                         y=rate, series=indicator if group else None, facet=group[1] if len(group) == 2 else None, percent=True)
        elif task.operation in ("conditional_distribution", "distribution"):
            reserved = {"measure", "panel", "n", "mean", "std", "min", "q1", "median", "q3", "max"}
            aliases = {name: fresh(name + "_group") for name in group if name in reserved}
            if aliases:
                source = add("rename", source, {"columns": aliases}, "為分組欄建立無衝突別名，保留原始定義")
                group = [aliases.get(name, name) for name in group]
            if presentation == "histogram":
                if len(measures) != 1 or len(group) > 1:
                    raise ContractError("presentation_shape", "直方圖需要指定單一數值欄位及至多一個分組", stage="presentation")
                if task.source in frames and not task.population and len(frames[task.source]) > 5000:
                    raise ContractError("capacity", "原始觀測超過直方圖的5000列上限，請選擇分布摘要或明確限定母體", stage="presentation")
                result = add("select", source, {"columns": measures + group}, "保留已指定直方圖的原始觀測，不抽樣")
                chart.update(source=result, chart_type="histogram", x=measures[0], series=group[0] if group else None)
                outputs.append(chart)
                compiled[key] = len(outputs) - 1
                continue
            long, by, indicator, active = source, group, None, None
            if task.operation == "conditional_distribution":
                indicator, active = fresh("event"), fresh("event_state")
                long = add("melt", source, {"id_vars": list(dict.fromkeys(group + measures)),
                           "value_vars": events, "variable": indicator, "value": active}, "獨立展開各事件，保留條件數值及原始0/1狀態")
                long = add("drop_null", long, {"columns": [active]}, "排除未知事件狀態，保留已知正例與負例")
                by = [*group, indicator, active]
                if task.comparison == "positive":
                    long = add("filter", long, {"filters": [{"column": active, "value": "1"}]}, "只比較各事件正例的條件分布")
                    by.remove(active)
            units = {c.name: c.unit for p in (profiles or {}).values() for c in p.columns if c.unit}
            result = add("distribution", long, {"by": by, "columns": measures,
                         "panel_by": group if indicator else group[1:], "units": {name: units[name] for name in measures if name in units},
                         "labels": {alias: name for name, alias in aliases.items()}},
                         "使用全部有效觀測計算各事件正負例條件分布；不同單位分面呈現")
            chart.update(source=result, chart_type="box", x=indicator or (group[0] if group else "measure"), y="median",
                         series=active if indicator and task.comparison == "both" else None, facet="panel", independent_axes=True)
        elif task.operation == "relationship":
            pair = list(dict.fromkeys(measures + events))
            if task.source in frames and not task.population and len(frames[task.source]) > 5000:
                raise ContractError("capacity", "原始觀測超過散點圖的5000列上限，請明確限定母體或要求抽樣", stage="presentation")
            result = add("select", source, {"columns": pair + group}, "保留成對原始數值，不重複觀測或先彙總")
            chart.update(source=result, chart_type="scatter", x=pair[0], y=pair[1], series=group[0] if group else None)
        elif task.operation == "correlation":
            result = add("correlation", source, {"columns": list(dict.fromkeys(measures + events)),
                         "method": task.method}, "對原始成對有效觀測計算相關係數")
            chart.update(source=result, chart_type="pivot", x="variable_x", series="variable_y", y="correlation")
        else:
            if task.aggregation == "count" and not measures:
                value = fresh("row_count")
                result = add("group_count", source, {"by": group, "output": value}, "按母體原始資料列計數")
                metric, measure = value, None
            else:
                metric, measure = fresh("metric_value"), fresh("metric")
                result = add("aggregate", source, {"by": group, "metrics": [
                    {"column": name, "operation": task.aggregation, "output": name} for name in measures]}, "按明確分組彙總數值指標")
                result = add("melt", result, {"id_vars": group, "value_vars": measures,
                             "variable": measure, "value": metric}, "整理指標名稱與數值，供呈現器綁定")
            if task.transform == "growth":
                previous, difference, growth = fresh("previous_value"), fresh("difference"), fresh("growth_percent")
                result = add("shift", result, {"column": metric, "by": [name for name in group if name != date_group] + ([measure] if measure else []),
                             "order_by": date_group, "output": previous}, "各分組與指標依日期取上一筆觀測，不假定缺少的日曆期間")
                result = add("arithmetic", result, {"left": metric, "right": previous, "operation": "subtract", "output": difference}, "計算與前一筆觀測的差額")
                result = add("arithmetic", result, {"left": difference, "right": previous, "operation": "divide", "scale": 100, "output": growth}, "差額÷前一筆觀測×100；首筆與零分母保留未知")
                metric = growth
                chart["percent"] = True
            elif task.transform == "share":
                denominator, share = fresh("share_total"), fresh("share_percent")
                by = [date_group if name == date_column else name
                      for name in task.share_within] + ([measure] if measure else [])
                total = add("aggregate", result, {"by": by, "metrics": [{"column": metric, "operation": "sum", "output": denominator}]}, "依明確分層與各指標計算占比分母")
                result = add("join" if by else "broadcast", [result, total], {"on": by} if by else {}, "對齊彙總值與各指標占比分母")
                result = add("arithmetic", result, {"left": metric, "right": denominator, "operation": "divide", "scale": 100, "output": share}, "彙總值÷同母體指標總值×100")
                metric = share
                chart["percent"] = True
            if task.top_n:
                if task.top_n > 5000:
                    raise ContractError("capacity", "排名要求超過5000列的呈現上限，請縮小範圍或分拆分析", stage="presentation")
                if len(measures) > 1:
                    raise ContractError("capacity", "多指標排名需要先明確選定排名指標，不能混合排序", stage="intent")
                result = add("sort", result, {"by": [metric], "ascending": False}, "依使用者要求排序指標")
                result = add("limit", result, {"count": task.top_n}, "保留使用者要求的前N項")
            # A matrix keeps unlike units in separate columns; no shared numeric axis.
            kind = presentation or ("line" if date_group else "pivot" if measure and len(group) == 1 else "bar")
            if kind == "pivot" and not ((measure and len(group) == 1) or (not measure and len(group) == 2)):
                raise ContractError("presentation_shape", "交叉表需一個分組與數值指標欄，請調整呈現要求", stage="presentation")
            chart.update(source=result, chart_type=kind, x=group[0] if group else (measure or metric), y=metric,
                         series=(measure or group[1]) if kind == "pivot" else (group[1] if len(group) == 2 else None),
                         facet=measure if kind != "pivot" and measure and len(measures) > 1 else None,
                         independent_axes=True)
        compiled[key] = len(outputs)
        outputs.append(chart)
    if len(steps) > 24:
        raise ContractError("capacity", "必要計算超過24步，請分拆分析；不會省略需求", stage="workflow")
    result = ToolWorkflow.model_validate({"steps": steps, "outputs": outputs,
        "explanation": "由已驗證分析契約編譯。事件率按各事件有效原始列計算分母；條件分布比較已知事件狀態，"
                       "不同數值單位使用獨立分面。缺值不補零；分布摘要包含有效數與四分位數。觀察關聯不代表因果。"})
    return result


def presentation_options(workflow, draft):
    contracts = {contract.id: contract for contract in draft.contracts}
    options = []
    for index, chart in enumerate(workflow.outputs):
        tasks = [contracts[rid] for rid in chart.requirement_ids]
        if any(getattr(task, "presentation", None) for task in tasks) or tasks[0].operation in (
            "correlation", "conditional_distribution", "distribution", "relationship"
        ):
            allowed = [chart.chart_type]
        else:
            allowed = ["bar", "line"] + (["pivot"] if chart.series and not chart.facet else [])
        options.append({"output_index": index, "allowed_chart_types": allowed,
                        "source": chart.source, "requirement_ids": chart.requirement_ids})
    return options


def revise_presentation(workflow, draft, revision):
    plan = workflow.model_copy(deep=True)
    options = presentation_options(workflow, draft)
    seen = set()
    for choice in revision.choices:
        if choice.output_index >= len(plan.outputs) or choice.output_index in seen:
            raise ContractError("invalid_presentation_index", "呈現選擇引用重複或不存在的結果", stage="presentation")
        seen.add(choice.output_index)
        if choice.chart_type not in options[choice.output_index]["allowed_chart_types"]:
            raise ContractError("incompatible_presentation", "所選圖型不符合結果表或使用者明確要求", stage="presentation")
        chart = plan.outputs[choice.output_index]
        chart.chart_type = choice.chart_type
        if choice.title:
            chart.title = choice.title
    return plan
