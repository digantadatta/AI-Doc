"""Tests for the agent tools, the agent loop (with a fake Qwen client) and the API endpoint.

None of these call a real model.
"""
import json
import os
import sys
from types import SimpleNamespace

import httpx2
import openai
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agent  # noqa: E402
import main  # noqa: E402
import medical_data  # noqa: E402


# --- medical_data helpers -------------------------------------------------

def test_match_symptoms_exact_and_fuzzy():
    results = medical_data.match_symptoms(["itching", "skin rash", "rash", "hgh fever", "zzzz"])
    matched = [r["matched"] for r in results]
    assert matched[0] == "itching"
    assert matched[1] == "skin_rash"
    assert "skin_rash" in [results[2]["matched"], *results[2]["alternatives"]]
    assert matched[3] == "high_fever"
    assert matched[4] is None


def test_predict_top_conditions_ranks_fungal_infection_first():
    top = medical_data.predict_top_conditions(["itching", "skin_rash", "nodal_skin_eruptions"])
    assert len(top) == 3
    assert top[0]["condition"] == "Fungal infection"
    assert top[0]["score"] >= top[1]["score"] >= top[2]["score"]


def test_predict_top_conditions_matches_original_predict():
    symptoms = ["continuous_sneezing", "shivering", "chills", "watering_from_eyes"]
    assert medical_data.predict_top_conditions(symptoms)[0]["condition"] == \
        medical_data.get_predicted_value(symptoms).strip()


def test_predict_top_conditions_rejects_unknown():
    with pytest.raises(ValueError):
        medical_data.predict_top_conditions(["not_a_symptom"])
    with pytest.raises(ValueError):
        medical_data.predict_top_conditions([])


def test_condition_details_parses_lists():
    details = medical_data.condition_details("fungal infection")
    assert details["condition"] == "Fungal infection"
    assert details["description"]
    assert len(details["precautions"]) >= 1
    assert "Fluconazole" in details["medications_commonly_listed"]
    assert all(isinstance(d, str) for d in details["diet"])
    assert medical_data.condition_details("definitely not a disease") is None


def test_assess_urgency_levels():
    assert medical_data.assess_urgency(["chest_pain", "sweating"])["level"] == "emergency"
    assert medical_data.assess_urgency(["itching"])["level"] == "self_care_and_monitor"


# --- tools -----------------------------------------------------------------

def test_run_tool_returns_json_and_handles_bad_input():
    out = json.loads(agent.run_tool("predict_condition", json.dumps({"symptoms": ["itching", "skin_rash"]})))
    assert out["top_conditions"][0]["condition"]
    assert "error" in json.loads(agent.run_tool("predict_condition", json.dumps({"symptoms": ["bogus"]})))
    urg = json.loads(agent.run_tool("assess_urgency", {"symptoms": "chest_pain, bogus"}))
    assert urg["level"] == "emergency" and urg["ignored_unknown_symptoms"] == ["bogus"]
    det = json.loads(agent.run_tool("get_condition_details", json.dumps({"condition": "Malaria"})))
    assert det["condition"] == "Malaria"
    assert "error" in json.loads(agent.run_tool("nope", "{}"))
    assert "error" in json.loads(agent.run_tool("match_symptoms", "{not json"))
    assert "error" in json.loads(agent.run_tool("get_condition_details", "{}"))


def test_tool_schemas_cover_every_function():
    names = {t["function"]["name"] for t in agent.TOOLS}
    assert names == set(agent.TOOL_FUNCTIONS)


def test_clean_strips_qwen_thinking():
    assert agent._clean("<think>hidden reasoning</think>\nSee a doctor.") == "See a doctor."


# --- agent loop with a fake client ----------------------------------------

def _response(content=None, tool_calls=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _call(call_id, name, arguments):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))


class FakeClient:
    def __init__(self, responses):
        self.requests = []
        self._responses = iter(responses)
        outer = self

        class _Completions:
            def create(self, **kwargs):
                outer.requests.append(json.loads(json.dumps(kwargs)))
                return next(outer._responses)

        self.chat = SimpleNamespace(completions=_Completions())


def test_run_agent_runs_tools_then_replies():
    client = FakeClient([
        _response(tool_calls=[_call("c1", "match_symptoms", {"descriptions": ["itchy skin", "rash"]})]),
        _response(tool_calls=[_call("c2", "predict_condition", {"symptoms": ["itching", "skin_rash"]})]),
        _response(content="<think>x</think>This could be a fungal infection. Please see a doctor."),
    ])

    result = agent.run_agent([{"role": "user", "content": "itchy skin and a rash"}], client=client)

    assert result["reply"] == "This could be a fungal infection. Please see a doctor."
    assert [s["tool"] for s in result["steps"]] == ["match_symptoms", "predict_condition"]
    first, last = client.requests[0], client.requests[-1]
    assert first["model"] == agent.MODEL and len(first["tools"]) == 4
    assert first["messages"][0]["role"] == "system"
    tool_msgs = [m for m in last["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["c1", "c2"]
    assert json.loads(tool_msgs[1]["content"])["top_conditions"][0]["condition"] == "Fungal infection"


def test_run_agent_stops_after_max_steps():
    looping = [_response(tool_calls=[_call(f"c{i}", "match_symptoms", {"descriptions": ["rash"]})])
               for i in range(agent.MAX_AGENT_STEPS)]
    result = agent.run_agent([{"role": "user", "content": "rash"}], client=FakeClient(looping))
    assert "too many steps" in result["reply"]
    assert len(result["steps"]) == agent.MAX_AGENT_STEPS


# --- Flask endpoint --------------------------------------------------------

@pytest.fixture
def client():
    return main.app.test_client()


def test_agent_page_and_existing_routes(client):
    for path in ("/", "/agent", "/about", "/contact", "/developer", "/blog"):
        assert client.get(path).status_code == 200, path


def test_api_validates_input(client):
    assert client.post("/api/agent", json={}).status_code == 400
    assert client.post("/api/agent", json={"messages": [{"role": "assistant", "content": "hi"}]}).status_code == 400
    too_long = [{"role": "user", "content": "x" * 2001}]
    assert client.post("/api/agent", json={"messages": too_long}).status_code == 400


def test_api_returns_agent_result(client, monkeypatch):
    monkeypatch.setattr(agent, "run_agent", lambda history: {"reply": "ok", "steps": []})
    resp = client.post("/api/agent", json={"messages": [{"role": "user", "content": "I have a headache"}]})
    assert resp.status_code == 200
    assert resp.get_json() == {"reply": "ok", "steps": []}


def _request():
    return httpx2.Request("POST", "http://localhost:11434/v1/chat/completions")


def test_api_reports_ollama_not_running(client, monkeypatch):
    def boom(history):
        raise openai.APIConnectionError(request=_request())

    monkeypatch.setattr(agent, "run_agent", boom)
    resp = client.post("/api/agent", json={"messages": [{"role": "user", "content": "hi"}]})
    assert resp.status_code == 503
    assert "Ollama" in resp.get_json()["error"]


def test_api_reports_missing_model(client, monkeypatch):
    def boom(history):
        raise openai.NotFoundError("model not found", response=httpx2.Response(404, request=_request()), body=None)

    monkeypatch.setattr(agent, "run_agent", boom)
    resp = client.post("/api/agent", json={"messages": [{"role": "user", "content": "hi"}]})
    assert resp.status_code == 503
    assert "ollama pull" in resp.get_json()["error"]
