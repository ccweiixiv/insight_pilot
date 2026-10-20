"""Typed table inference and lineage checks without executing the analysis."""
from copy import deepcopy

import pandas as pd

from backend.contracts import ContractError


def validate_semantics(workflow, frames, profiles=None):
    units = {c.name: c.unit for p in (profiles or {}).values() for c in p.columns if c.unit}
    tables = {}
    for source, frame in frames.items():
        tables[source] = {"fields": {name: {"type": "number" if pd.api.types.is_numeric_dtype(frame[name]) else "text",
            "origins": [name], "units": [units[name]] if units.get(name) else [], "expanded_count": False}
            for name in frame.columns}, "grain": [], "expanded": {}, "selected": set()}

    def fail(code, message, stage="workflow"):
        raise ContractError(code, message, stage=stage)

    def numeric(fields, names, where):
        for name in names:
            if fields[name]["type"] != "number":
                fail("numeric_type", f"{where} 的 {name} 需要數值欄位")

    def value(origins=(), unit=(), expanded_count=False):
        return {"type": "number", "origins": list(origins), "units": list(unit), "expanded_count": expanded_count}

    for step in workflow.steps:
        table = deepcopy(tables[step.inputs[0]])
        fields, p = table["fields"], step.parameters
        if step.tool == "select":
            table["fields"] = {name: fields[name] for name in p["columns"]}
        elif step.tool == "rename":
            mapping = p["columns"]
            table["fields"] = {mapping.get(name, name): field for name, field in fields.items()}
            table["grain"] = [mapping.get(name, name) for name in table["grain"]]
            table["expanded"] = {mapping.get(name, name): {**meta, "value": mapping.get(meta["value"], meta["value"])}
                                 for name, meta in table["expanded"].items()}
            table["selected"] = {mapping.get(name, name) for name in table["selected"]}
        elif step.tool == "filter":
            for condition in p["filters"]:
                if condition.get("op", "eq") == "eq":
                    table["selected"].add(condition["column"])
        elif step.tool == "melt":
            lost = set(table["grain"]) - set(p["id_vars"]) - set(p["value_vars"])
            if lost:
                fail("lost_grain", f"步驟 {step.id} 丟掉已彙總的分組鍵 {sorted(lost)}；若要合併群組需明確再彙總")
            variable, val = p.get("variable", "indicator"), p.get("value", "value")
            selected = [fields[name] for name in p["value_vars"]]
            merged = value({origin for field in selected for origin in field["origins"]},
                           {unit for field in selected for unit in field["units"]})
            merged["type"] = "number" if all(field["type"] == "number" for field in selected) else "text"
            table["fields"] = {name: fields[name] for name in p["id_vars"]}
            table["fields"].update({variable: {"type": "text", "origins": merged["origins"], "units": [], "expanded_count": False}, val: merged})
            table["grain"] = [*table["grain"], variable] if table["grain"] else []
            table["expanded"][variable] = {"value": val, "multiple": len(p["value_vars"]) > 1}
        elif step.tool in ("aggregate", "group_count", "distribution"):
            by = p["by"]
            pooled_count = any(meta["multiple"] and selector not in by and selector not in table["selected"]
                               for selector, meta in table["expanded"].items())
            result = {name: fields[name] for name in by}
            if step.tool == "group_count":
                result[p["output"]] = value(expanded_count=pooled_count)
            elif step.tool == "aggregate":
                for metric in p["metrics"]:
                    if metric["operation"] not in ("count", "nunique"):
                        numeric(fields, [metric["column"]], step.id)
                    field = fields[metric["column"]]
                    counting = metric["operation"] in ("count", "nunique")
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
        elif step.tool == "numeric_bucket":
            numeric(fields, [p["column"]], step.id)
            table["fields"][p["output"]] = {**fields[p["column"]], "type": "text", "units": []}
        elif step.tool in ("date_bucket", "shift"):
            table["fields"][p["output"]] = deepcopy(fields[p["column"]])
        elif step.tool == "fill_null":
            numeric(fields, p["columns"], step.id)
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
