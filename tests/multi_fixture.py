"""Deterministic model boundary for tests; all joins/aggregation still run for real."""
from types import SimpleNamespace

from backend.models import (
    AgentReview,
    AnalysisIntent,
    AnalysisRequirement,
    ContractAssessment,
    ContractDraft,
    ToolWorkflow,
)
from backend.multi_analysis import MultiIntent, MultiProposal


def structured_call(schema, instruction, payload, metric):
    if schema is AgentReview:
        return AgentReview(approved=True, reason="關聯欄位與按地區加總符合訂單與客戶定義")
    if schema is ContractAssessment:
        return ContractAssessment()
    data = payload["data"]
    if issubclass(schema, ContractDraft):
        request = payload["request"]
        original = request["original"]
        text = original + " " + " ".join(request["revisions"])
        if len(data) == 1:
            return ContractDraft(goal=original, contracts=[
                {"id": "rates", "question": "各群組事件率", "source": "source", "source_quote": original,
                 "operation": "event_rate", "events": ["converted", "returned"], "group_by": ["group"]},
                {"id": "contrast", "question": "事件正負例的數值條件分布", "source": "source", "source_quote": original,
                 "operation": "conditional_distribution", "events": ["converted", "returned"], "measures": ["age", "spend"]},
            ])
        orders = next(k for k, v in data.items() if v["name"].endswith("orders.csv"))
        customers = next(k for k, v in data.items() if v["name"].endswith("customers.csv"))
        if "關聯不明" in text and "customer_id 對應 id" not in text:
            return ContractDraft(goal=original, clarification="訂單 customer_id 是否對應客戶 id？請補充。")
        return ContractDraft(goal="各地區訂單金額", joins=[
            {"id": "join_1", "left": orders, "right": customers,
             "left_on": [f"{orders}::customer_id"], "right_on": [f"{customers}::id"],
             "evidence": "使用者補充 customer_id 對應 id；客戶資料每個id唯一", "evidence_quote": "customer_id 對應 id"}], contracts=[
            {"id": "sales", "question": "各地區訂單金額", "source": "join_1", "source_quote": original,
             "operation": "aggregate", "group_by": [f"{customers}::region"],
             "measures": [f"{orders}::amount"], "aggregation": "sum"}])
    orders = next(k for k, v in data.items() if v["name"].endswith("orders.csv"))
    customers = next(k for k, v in data.items() if v["name"].endswith("customers.csv"))
    col = lambda source, name: f"{source}::{name}"
    intent = AnalysisIntent(goal="各地區訂單金額", requirements=[AnalysisRequirement(
        id="sales", question="各地區訂單金額", kind="comparison", aggregation="sum",
        dimensions=[col(customers, "region")], measures=[col(orders, "amount")])])
    if schema is MultiIntent:
        if "關聯不明" in payload["question"] and "customer_id 對應 id" not in payload["question"]:
            return MultiIntent(clarification="訂單 customer_id 是否對應客戶 id？請補充。")
        return MultiIntent(intent=intent)
    assert schema is MultiProposal
    return MultiProposal(workflow=ToolWorkflow.model_validate({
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
        "explanation": "訂單與客戶以 customer_id/id 多對一左合併，按地區加總金額；空鍵不匹配。"}))


class ExplanationModel:
    def invoke(self, _prompt):
        return SimpleNamespace(content="依兩份資料計算各地區訂單總額，詳見圖表。", usage_metadata={})
