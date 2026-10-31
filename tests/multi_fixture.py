"""Deterministic model boundary for tests; all joins/aggregation still run for real."""
from types import SimpleNamespace

from backend.models import (
    AgentReview,
    DagIntentResponse,
    ToolWorkflow,
)


def structured_call(schema, instruction, payload, metric):
    if schema is AgentReview:
        return AgentReview(approved=True, reason="關聯欄位與按地區加總符合訂單與客戶定義")
    data = payload["data"]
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
