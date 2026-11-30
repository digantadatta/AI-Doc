"""Tests for the agent tools, the agent loop (with a fake Claude client) and the API endpoint.

None of these call the real Claude API.
"""
import json
import os
import sys
from types import SimpleNamespace

import anthropic
import httpx2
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

def test_tools_return_json():
    out = json.loads(agent.predict_condition.call({"symptoms": ["itching", "skin_rash"]}))
    assert out["top_conditions"][0]["condition"]
    err = json.loads(agent.predict_condition.call({"symptoms": ["bogus"]}))
    assert "error" in err
    urg = json.loads(agent.assess_urgency.call({"symptoms": ["chest_pain", "bogus"]}))
    assert urg["level"] == "emergency" and urg["ignored_unknown_symptoms"] == ["bogus"]
    det = json.loads(agent.get_condition_details.call({"condition": "Malaria"}))
    assert det["condition"] == "Malaria"


# --- agent loop with a fake client ----------------------------------------

def _msg(blocks, stop_reason):
    return SimpleNamespace(content=blocks, stop_reason=stop_reason)


class FakeClient:
    def __init__(self, messages):
        self.calls = []
        outer = self

        class _Messages:
            def tool_runner(self, **kwargs):
                outer.calls.append(kwargs)
                return iter(messages)

        self.beta = SimpleNamespace(messages=_Messages())


def test_run_agent_collects_steps_and_reply():
    tool_use = SimpleNamespace(type="tool_use", name="match_symptoms", input={"descriptions": ["rash"]})
    text = SimpleNamespace(type="text", text="This could be a fungal infection. Please see a doctor.")
    client = FakeClient([_msg([tool_use], "tool_use"), _msg([text], "end_turn")])

    result = agent.run_agent([{"role": "user", "content": "I have a rash"}], client=client)

    assert result["reply"].startswith("This could be")
    assert result["steps"] == [{"tool": "match_symptoms", "input": {"descriptions": ["rash"]}}]
    call = client.calls[0]
    assert call["model"] == agent.MODEL
    assert call["fallbacks"] == "default"
    assert len(call["tools"]) == 4


def test_run_agent_handles_refusal():
    client = FakeClient([_msg([], "refusal")])
    result = agent.run_agent([{"role": "user", "content": "hi"}], client=client)
    assert result["reply"] == agent.REFUSAL_REPLY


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


def test_api_without_any_credentials(client, monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", os.path.join(os.path.dirname(__file__), "no-such-config"))
    resp = client.post("/api/agent", json={"messages": [{"role": "user", "content": "hi"}]})
    assert resp.status_code == 503
    assert "ANTHROPIC_API_KEY" in resp.get_json()["error"]


def test_api_reports_missing_key(client, monkeypatch):
    def boom(history):
        request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        raise anthropic.AuthenticationError("bad key", response=httpx2.Response(401, request=request), body=None)

    monkeypatch.setattr(agent, "run_agent", boom)
    resp = client.post("/api/agent", json={"messages": [{"role": "user", "content": "hi"}]})
    assert resp.status_code == 503
    assert "ANTHROPIC_API_KEY" in resp.get_json()["error"]
