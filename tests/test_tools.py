import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ValidationError

from pc import tools


EXPECTED_EXPRESSIONS = {
    "happy",
    "sad",
    "angry",
    "neutral",
    "tired",
    "warning",
}


def test_set_expression_openai_schema_contains_literal_enum():
    schema = convert_to_openai_tool(tools.set_expression)
    parameters = schema["function"]["parameters"]
    expression_field = parameters["properties"]["type"]

    assert schema["function"]["name"] == "set_expression"
    assert parameters["required"] == ["type"]
    assert expression_field["type"] == "string"
    assert set(expression_field["enum"]) == EXPECTED_EXPRESSIONS


def test_set_expression_posts_matching_type(monkeypatch):
    calls = []

    def fake_post(endpoint, payload):
        calls.append((endpoint, payload))
        return True, "ok"

    monkeypatch.setattr(tools, "_post", fake_post)

    result = tools.set_expression.invoke({"type": "warning"})

    assert result == "expression set to warning"
    assert calls == [("/set_expression", {"type": "warning"})]


def test_set_expression_rejects_invalid_type_before_post(monkeypatch):
    def unexpected_post(_endpoint, _payload):
        pytest.fail("invalid expression reached the network layer")

    monkeypatch.setattr(tools, "_post", unexpected_post)

    with pytest.raises(ValidationError):
        tools.set_expression.invoke({"type": "confused"})
