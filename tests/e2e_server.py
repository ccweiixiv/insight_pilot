"""Test-only server with deterministic model responses and real storage/calculation."""
import importlib
import json
from types import SimpleNamespace

from backend import agent
from backend.app import app  # noqa: F401
from backend.models import DatasetMetadata
from tests.multi_fixture import ExplanationModel, structured_call

api_module = importlib.import_module("backend.app")
class E2EModel(ExplanationModel):
    def with_structured_output(self, schema, **_kwargs):
        def invoke(messages):
            parsed = structured_call(schema, messages[0][1], json.loads(messages[1][1]), "test_model")
            return {"parsed": parsed, "parsing_error": None,
                    "raw": SimpleNamespace(usage_metadata={"input_tokens": 10, "output_tokens": 5}, tool_calls=[])}
        return SimpleNamespace(invoke=invoke)


agent._model = E2EModel


def metadata_suggestion(schema, instruction, payload, metric):
    assert schema is DatasetMetadata
    return DatasetMetadata(description="AI 草稿：每列為一筆觀測，請確認。", columns=[
        {"name": c["name"], "description": f"AI 草稿：{c['name']} 意義待確認", "unit": "", "codes": ""}
        for c in payload["columns"]])


api_module._structured_call = metadata_suggestion
