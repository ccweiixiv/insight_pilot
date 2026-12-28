"""Typed table inference and lineage checks without executing the analysis."""
from copy import deepcopy

import pandas as pd

from backend.contracts import ContractError
from backend.dates import misordered_text
from backend.units import same_scale


def _dtype(series):
    if pd.api.types.is_bool_dtype(series): return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series): return "date"
    if pd.api.types.is_numeric_dtype(series): return "number"
    return "text"


def validate_semantics(workflow, frames, profiles=None):
    units = {c.name: c.unit for p in (profiles or {}).values() for c in p.columns if c.unit}
    tables = {}
    for source, frame in frames.items():
        tables[source] = {"fields": {name: {"type": _dtype(frame[name]),
            "origins": [name], "units": [units[name]] if units.get(name) else [], "expanded_count": False,
            "nullable": bool(frame[name].isna().any())}
            for name in frame.columns}, "grain": [], "expanded": {}, "selected": set()}

    def fail(code, message, stage="workflow"):
        raise ContractError(code, message, stage=stage)

    def numeric(fields, names, where):
        for name in names:
            if fields[name]["type"] != "number":
                fail("numeric_type", f"{where} 的 {name} 需要數值欄位")

    def orderable(field, name, where):
        """Smallest and largest also work on dates, and on text that sorts in its real order."""
        if field["type"] == "text" and len(field["origins"]) == 1:
            for frame in frames.values():
                origin = field["origins"][0]
                if origin in frame and _dtype(frame[origin]) == "text" and (
                        example := misordered_text(frame[origin])):
                    fail("text_order", f"{where} 的 {name} 是文字，依字元比大小會出錯（例如 {example}）；"
                                       "請先 cast 為日期或數值")

    def value(origins=(), unit=(), expanded_count=False, nullable=True):
        return {"type": "number", "origins": list(origins), "units": list(unit),
                "expanded_count": expanded_count, "nullable": nullable}

    def remap_expansions(table, retained, mapping):
        old_selected = set(table["selected"])
        selector_mapping = {}
        expanded = {}
        for selector, meta in table["expanded"].items():
            selector_retained = selector.startswith("__") or selector in retained
            new_selector = (mapping.get(selector, selector) if selector_retained
                            else f"__expanded__{selector}")
            value_retained = meta["value"] in retained
            new_value = mapping.get(meta["value"], meta["value"]) if value_retained else "__rows__"
            selector_mapping[selector] = new_selector
            expanded[new_selector] = {**deepcopy(meta), "value": new_value}
        table["expanded"] = expanded
        table["selected"] = {
            mapping.get(name, name) for name in old_selected if name in retained
        } | {
            selector_mapping[name] for name in old_selected if name in selector_mapping
        }

    def project_table(table, columns, mapping=None):
        mapping = mapping or {}
        fields = table["fields"]
        retained = set(columns)
        remap_expansions(table, retained, mapping)
        table["fields"] = {mapping.get(name, name): deepcopy(fields[name]) for name in columns}
        table["grain"] = [mapping.get(name, name) for name in table["grain"] if name in retained]

    def melt_table(table, parameters, step_id):
        fields = table["fields"]
        id_vars = parameters["id_vars"]
        value_vars = parameters["value_vars"]
        lost = set(table["grain"]) - set(id_vars) - set(value_vars)
        if lost:
            fail("lost_grain", f"步驟 {step_id} 丟掉已彙總的分組鍵 {sorted(lost)}；若要合併群組需明確再彙總")
        variable = parameters.get("variable", "indicator")
        value_name = parameters.get("value", "value")
        selected = [fields[name] for name in value_vars]
        origins = {origin for field in selected for origin in field["origins"]}
        units = {unit for field in selected for unit in field["units"]}
        merged = value(
            sorted(origins),
            sorted(units),
            expanded_count=any(field["expanded_count"] for field in selected),
            nullable=any(field.get("nullable", True) for field in selected),
        )
        merged["type"] = "number" if all(field["type"] == "number" for field in selected) else "text"
        retained_grain = [name for name in table["grain"] if name in id_vars]
        remap_expansions(table, set(id_vars), {})
        previous_expanded = table["expanded"]
        table["fields"] = {name: deepcopy(fields[name]) for name in id_vars}
        table["fields"].update({
            variable: {**value(sorted(origins), nullable=False), "type": "text"},
            value_name: merged,
        })
        table["grain"] = [*retained_grain, variable] if retained_grain else []
        table["expanded"] = {
            **previous_expanded,
            variable: {"value": value_name, "multiple": len(value_vars) > 1},
        }

    def expression(expr, fields):
        children = [expression(child, fields) for child in expr.get("args", [])]
        origins = {origin for child in children for origin in child["origins"]}
        if expr.get("op") == "column":
            return deepcopy(fields[expr["column"]])
        if expr.get("op") == "literal":
            item = expr.get("value")
            # A null literal adopts the type of the other case/coalesce branches.
            # Treating it as text made ordinary ``case_when(cond, number, null)``
            # unusable by later numeric tools even though Pandas produces a
            # nullable numeric series at runtime.
            kind = ("null" if item is None else "boolean" if isinstance(item, bool)
                    else "number" if isinstance(item, (int, float)) else "text")
            return {**value(nullable=item is None), "type": kind}
        if expr.get("op") == "divide" and len(children) > 1 and children[1]["expanded_count"]:
            fail("expanded_denominator", "比例分母來自展開或一對多合併後的列數；需使用原始粒度的有效觀測數")
        operation = expr.get("op")
        if operation in {"add", "subtract", "multiply", "divide"} and any(
            child["type"] != "number" for child in children
        ):
            fail("expression_type", f"{operation} 只接受數值運算元")
        if operation == "convert_unit":
            if children[0]["type"] != "number":
                fail("expression_type", "convert_unit 只接受數值運算元")
            for unit in children[0]["units"]:
                if not same_scale(unit, expr["from_unit"]):
                    fail("unit_mismatch", f"來源欄位的單位是「{unit}」，但 convert_unit 的 from_unit 寫成"
                                          f"「{expr['from_unit']}」")
            return {**children[0], "origins": list(origins), "units": [expr["to_unit"]]}
        if operation in {"add", "subtract"} and any(
            not same_scale(left, right) for left in children[0]["units"] for right in children[1]["units"]
        ):
            fail("unit_mismatch", f"{operation} 的兩邊單位不同（{'、'.join(children[0]['units'])} 與 "
                                  f"{'、'.join(children[1]['units'])}）；請先用 convert_unit 換成同一單位")
        if operation in {"and", "or", "not"} and any(child["type"] != "boolean" for child in children):
            fail("expression_type", f"{operation} 只接受布林運算元")
        if operation in {"contains", "starts_with"} and children[0]["type"] != "text":
            fail("expression_type", f"{operation} 的第一個運算元必須是文字")
        if operation == "concat":
            return {**value(origins, nullable=any(child["nullable"] for child in children)),
                    "type": "text"}
        if operation == "case_when" and any(
            children[index]["type"] != "boolean" for index in range(0, len(children) - 1, 2)
        ):
            fail("expression_type", "case_when 每個 condition 都必須是布林值")
        if expr.get("op") in {"coalesce", "case_when"}:
            candidates = (children if expr.get("op") == "coalesce"
                          else [*children[1:-1:2], children[-1]])
            kinds = {child["type"] for child in candidates if child["type"] != "null"}
            kind = next(iter(kinds)) if len(kinds) == 1 else "text"
            return {**value(origins, nullable=any(child["nullable"] for child in candidates)),
                    "type": kind}
        units = []
        if operation in {"add", "subtract"} and len(children) == 2:
            units = children[0]["units"] if set(children[0]["units"]) == set(children[1]["units"]) else []
        elif operation == "multiply":
            nonempty = [child["units"] for child in children if child["units"]]
            units = nonempty[0] if len(nonempty) == 1 else []
        elif operation == "divide" and len(children) == 2:
            units = ([] if set(children[0]["units"]) == set(children[1]["units"])
                     else children[0]["units"] if children[0]["units"] and not children[1]["units"] else [])
        kind = "boolean" if expr.get("op") in {"eq", "ne", "gt", "ge", "lt", "le", "and", "or", "not", "is_null", "contains", "starts_with"} else "number"
        return {**value(origins, units, nullable=any(child["nullable"] for child in children)), "type": kind}

    for step in workflow.steps:
        table = deepcopy(tables[step.inputs[0]])
        fields, p = table["fields"], step.parameters
        if step.tool == "project":
            project_table(table, p["columns"], p.get("rename"))
        elif step.tool == "cast":
            for item in p["casts"]:
                if item["dtype"] == "text" and item.get("format") and fields[item["column"]]["type"] != "date":
                    fail("date_type", f"步驟 {step.id} 的 {item['column']} 必須先 cast 為日期，才能用 format 寫成文字")
                table["fields"][item["output"]] = {**deepcopy(fields[item["column"]]),
                    "type": item["dtype"], "nullable": item.get("errors", "error") == "null" or fields[item["column"]].get("nullable", True)}
        elif step.tool == "derive":
            for name, expr in p["columns"].items():
                table["fields"][name] = expression(expr, fields)
        elif step.tool == "date":
            for item in p["operations"]:
                if fields[item["column"]]["type"] != "date":
                    fail("date_type", f"步驟 {step.id} 的 {item['column']} 必須先 cast 為日期")
                if item.get("other_column") and fields[item["other_column"]]["type"] != "date":
                    fail("date_type", f"步驟 {step.id} 的 {item['other_column']} 必須先 cast 為日期")
                kind = "date" if item["operation"] == "bucket" else "number"
                if item["operation"] == "shift":
                    kind = "date"
                origins = set(fields[item["column"]]["origins"])
                if item.get("other_column"):
                    origins |= set(fields[item["other_column"]]["origins"])
                table["fields"][item["output"]] = {
                    **deepcopy(fields[item["column"]]), "type": kind,
                    "origins": list(origins), "units": [],
                }
        elif step.tool == "select":
            project_table(table, p["columns"])
        elif step.tool == "rename":
            mapping = p["columns"]
            table["fields"] = {mapping.get(name, name): field for name, field in fields.items()}
            table["grain"] = [mapping.get(name, name) for name in table["grain"]]
            table["expanded"] = {mapping.get(name, name): {**meta, "value": mapping.get(meta["value"], meta["value"])}
                                 for name, meta in table["expanded"].items()}
            table["selected"] = {mapping.get(name, name) for name in table["selected"]}
        elif step.tool == "filter":
            if "condition" in p and expression(p["condition"], fields)["type"] != "boolean":
                fail("expression_type", f"步驟 {step.id} 的 filter condition 必須是布林值")
            for condition in p.get("filters", []):
                if condition.get("op", "eq") == "eq":
                    table["selected"].add(condition["column"])
        elif step.tool == "melt":
            melt_table(table, p, step.id)
        elif step.tool in ("aggregate", "group_count", "distribution"):
            by = p["by"]
            pooled_count = any(meta["multiple"] and selector not in by and selector not in table["selected"]
                               for selector, meta in table["expanded"].items())
            result = {name: fields[name] for name in by}
            if step.tool == "group_count":
                result[p["output"]] = value(expanded_count=pooled_count)
            elif step.tool == "aggregate":
                for metric in p["metrics"]:
                    counting = metric["operation"] in ("count", "nunique", "row_count")
                    field = fields[metric["column"]] if metric.get("column") else value()
                    if metric["operation"] in ("min", "max") and field["type"] in ("date", "text"):
                        orderable(field, metric["column"], step.id)
                        result[metric["output"]] = deepcopy(field)
                        continue
                    if not counting:
                        numeric(fields, [metric["column"]], step.id)
                    result[metric["output"]] = value(field["origins"], [] if counting else field["units"],
                        expanded_count=counting and pooled_count)
            else:
                numeric(fields, p["columns"], step.id)
                origins = {origin for name in p["columns"] for origin in fields[name]["origins"]}
                for name in ("n", "mean", "std", "min", "q1", "median", "q3", "max"):
                    result[name] = value(origins)
                for name in ("measure", "panel"):
                    result[name] = {"type": "text", "origins": list(origins), "units": [], "expanded_count": False}
            table["fields"], table["grain"], table["expanded"] = result, by, {}
        elif step.tool in ("join", "broadcast"):
            table["fields"].update(deepcopy(tables[step.inputs[1]]["fields"]))
            if step.tool == "join" and p.get("cardinality") == "one_to_many":
                table["expanded"]["__join__"] = {"value": "__rows__", "multiple": True}
        elif step.tool == "union":
            other_fields = tables[step.inputs[1]]["fields"]
            merged_fields = {}
            for name in p["columns"]:
                left, right = fields[name], other_fields[name]
                kinds = {left["type"], right["type"]} - {"null"}
                if len(kinds) > 1:
                    fail("union_type", f"步驟 {step.id} 的 union 欄位 {name} 型別不相容")
                merged_fields[name] = {
                    **deepcopy(left),
                    "type": next(iter(kinds), "null"),
                    "origins": sorted(set(left["origins"]) | set(right["origins"])),
                    "units": sorted(set(left["units"]) | set(right["units"])),
                    "expanded_count": left["expanded_count"] or right["expanded_count"],
                    "nullable": left.get("nullable", True) or right.get("nullable", True),
                }
            table["fields"] = merged_fields
        elif step.tool == "reshape":
            if p["operation"] == "melt":
                melt_table(table, p, step.id)
            else:
                project_table(table, p["index"])
                table["grain"] = list(p["index"])
                table["expanded"] = {}
        elif step.tool == "arithmetic":
            numeric(fields, [p["left"], p["right"]], step.id)
            if p["operation"] == "divide" and fields[p["right"]]["expanded_count"]:
                fail("expanded_denominator", "事件率分母來自展開後的列數；需使用原始有效觀測數")
            origins = set(fields[p["left"]]["origins"]) | set(fields[p["right"]]["origins"])
            table["fields"][p["output"]] = value(origins)
        elif step.tool == "correlation":
            numeric(fields, p["columns"], step.id)
            if any(meta["multiple"] and selector not in table["selected"]
                   for selector, meta in table["expanded"].items()):
                fail("pooled_events", "相關分析混合了展開後的不同指標並重複原始觀測；需對原始數值欄計算，或明確分別分析")
            origins = {origin for name in p["columns"] for origin in fields[name]["origins"]}
            table["fields"] = {name: {"type": "text", "origins": list(origins), "units": [], "expanded_count": False}
                               for name in ("variable_x", "variable_y")}
            table["fields"]["correlation"] = value(origins)
            table["grain"], table["expanded"] = ["variable_x", "variable_y"], {}
        elif step.tool in ("numeric_bucket", "bin"):
            numeric(fields, [p["column"]], step.id)
            table["fields"][p["output"]] = {**fields[p["column"]], "type": "text", "units": []}
        elif step.tool == "window":
            if p["operation"] not in ("lag", "lead"):
                numeric(fields, [p["column"]], step.id)
            if p.get("require_consecutive") and fields[p["order_by"]]["type"] != "date":
                fail("date_type", f"步驟 {step.id} 的連續期間排序欄位必須是日期")
            table["fields"][p["output"]] = deepcopy(fields[p["column"]])
            table["fields"][p["output"]]["nullable"] = True
            if p["operation"] == "growth":
                table["fields"][p["output"]]["units"] = []
        elif step.tool in ("date_bucket", "shift"):
            table["fields"][p["output"]] = deepcopy(fields[p["column"]])
        elif step.tool == "fill_null":
            numeric(fields, p["columns"], step.id)
        elif step.tool in ("filter", "sort", "limit", "assert"):
            pass
        tables[step.id] = table
    for chart in workflow.outputs:
        fields = tables[chart.source]["fields"]
        if chart.y and fields[chart.y]["type"] != "number":
            fail("numeric_y", f"{chart.title}：Y 欄位 {chart.y} 不是數值；呈現應依結果表的欄位角色綁定", "presentation")
        if chart.y and len(fields[chart.y]["units"]) > 1 and chart.chart_type != "pivot" and not (chart.facet and chart.independent_axes):
            fail("mixed_units", f"{chart.title}：不同單位需要獨立分面或分欄，不能共用數值軸", "presentation")
    # Public schema contains only serializable lineage and grain, never intermediate observations.
    return {ref: {"fields": meta["fields"], "grain": meta["grain"], "expanded": meta["expanded"]}
            for ref, meta in tables.items()}
