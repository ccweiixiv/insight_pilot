"""Deterministic model boundary for tests; all joins/aggregation still run for real."""
from types import SimpleNamespace

from backend.models import (
    AgentReview,
    DagIntentResponse,
    ToolWorkflow,
)


def _event_call(schema):
    """Single-source event scenario: per-group event rates and per-outcome distributions."""
    if schema is DagIntentResponse:
        return DagIntentResponse.model_validate({"intent": {
            "goal": "各組事件率與事件正負例的數值分布",
            "requirements": [
                {"id": "rates", "question": "比較每組 converted 與 returned 的事件率",
                 "required_columns": ["group", "converted", "returned"],
                 "calculation": "每組每個事件的發生數 ÷ 該事件的有效觀測數 × 100",
                 "evidence_quotes": ["每組 converted 與 returned 的事件率"]},
                {"id": "dist", "question": "比較兩事件正負例的 age 和 spend 分布",
                 "required_columns": ["converted", "returned", "age", "spend"],
                 "calculation": "按事件與正負例分組，計算 age、spend 的描述統計",
                 "evidence_quotes": ["兩事件正負例的 age 和 spend 分布"]},
            ],
        }})
    assert schema is ToolWorkflow
    col = lambda name: {"op": "column", "column": name}
    return ToolWorkflow.model_validate({
        "workflow_version": 2,
        "steps": [
            {"id": "long", "tool": "reshape", "inputs": ["source"], "parameters": {
                "operation": "melt", "id_vars": ["group", "age", "spend"],
                "value_vars": ["converted", "returned"], "variable": "event", "value": "active"},
             "purpose": "將兩個事件展開為長表，每列標示事件與是否發生"},
            {"id": "counts", "tool": "aggregate", "inputs": ["long"], "parameters": {
                "by": ["group", "event"], "metrics": [
                    {"column": "active", "operation": "count", "output": "observed"},
                    {"column": "active", "operation": "sum", "output": "positives"}]},
             "purpose": "按組與事件計算有效觀測數與發生數"},
            {"id": "rates", "tool": "derive", "inputs": ["counts"], "parameters": {"columns": {
                "rate_percent": {"op": "multiply", "args": [
                    {"op": "divide", "args": [col("positives"), col("observed")]},
                    {"op": "literal", "value": 100}]}}},
             "purpose": "事件率 = 發生數 ÷ 有效觀測數 × 100"},
            {"id": "stats", "tool": "distribution", "inputs": ["long"], "parameters": {
                "by": ["event", "active"], "columns": ["age", "spend"]},
             "purpose": "按事件與正負例計算 age、spend 的描述統計"},
        ],
        "outputs": [
            {"source": "rates", "requirement_ids": ["rates"], "title": "各組事件率",
             "chart_type": "bar", "x": "group", "y": "rate_percent", "series": "event"},
            {"source": "stats", "requirement_ids": ["dist"], "title": "事件正負例的數值分布",
             "chart_type": "table", "x": "event", "series": "active"},
        ],
        "explanation": "分母為每組每個事件的有效觀測數；未知事件不視為零。分布按事件與正負例分組。"})


def structured_call(schema, instruction, payload, metric):
    if schema is AgentReview:
        return AgentReview(approved=True, reason="關聯欄位與按地區加總符合訂單與客戶定義")
    data = payload["data"]
    if any(v["name"].endswith("engagement.csv") for v in data.values()):
        return _event_call(schema)
    if schema is DagIntentResponse:
        request = payload["request"]
        original = request["original"]
        text = original + " " + " ".join(request["revisions"])
        orders = next(k for k, v in data.items() if v["name"].endswith("orders.csv"))
        customers = next(k for k, v in data.items() if v["name"].endswith("customers.csv"))
        if "關聯不明" in text and "customer_id 對應 id" not in text:
            return DagIntentResponse(clarification_questions=[{
                "question": "訂單 customer_id 是否對應客戶 id？",
                "options": ["是，採多對一關聯", "否，使用其他關聯鍵"],
            }])
        return DagIntentResponse.model_validate({"intent": {
            "goal": "各地區訂單金額",
            "requirements": [{
                "id": "sales", "question": "各地區訂單金額",
                "sources": [orders, customers],
                "required_columns": [f"{orders}::customer_id", f"{orders}::amount",
                                     f"{customers}::id", f"{customers}::region"],
                "calculation": "customer_id 對應 id 多對一左合併，再按地區加總 amount",
                "evidence_quotes": ["customer_id 對應 id"],
            }],
        }})
    orders = next(k for k, v in data.items() if v["name"].endswith("orders.csv"))
    customers = next(k for k, v in data.items() if v["name"].endswith("customers.csv"))
    col = lambda source, name: f"{source}::{name}"
    assert schema is ToolWorkflow
    return ToolWorkflow.model_validate({
        "workflow_version": 2,
        "steps": [
            {"id": "combined", "tool": "join", "inputs": [orders, customers],
             "parameters": {"left_on": [col(orders, "customer_id")], "right_on": [col(customers, "id")],
                            "how": "left", "cardinality": "many_to_one"},
             "purpose": "訂單 customer_id 對應客戶 id，以多對一左合併保留全部訂單"},
            {"id": "totals", "tool": "aggregate", "inputs": ["combined"],
             "parameters": {"by": [col(customers, "region")],
                            "metrics": [{"column": col(orders, "amount"), "operation": "sum", "output": "revenue"}]},
             "purpose": "按客戶地區加總訂單金額"}],
        "outputs": [{"source": "totals", "requirement_ids": ["sales"], "title": "各地區訂單金額",
                     "chart_type": "bar", "x": col(customers, "region"), "y": "revenue"}],
        "explanation": "訂單與客戶以 customer_id/id 多對一左合併，按地區加總金額；空鍵不匹配。"})


class ExplanationModel:
    def invoke(self, _prompt):
        return SimpleNamespace(content="依兩份資料計算各地區訂單總額，詳見圖表。", usage_metadata={})
