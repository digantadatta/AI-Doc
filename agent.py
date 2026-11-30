"""Agentic AI Doc: a Qwen agent that talks with the patient and uses the trained model as tools.

The agent talks to Qwen through an OpenAI-compatible chat API. By default that is a local
Ollama server (``qwen3:4b``); point ``QWEN_BASE_URL`` / ``QWEN_MODEL`` / ``QWEN_API_KEY`` at any
other OpenAI-compatible Qwen endpoint (for example a hosted Qwen API) to use that instead.
Each tool is a plain Python function over the local datasets and the SVC model in ``medical_data``.
"""
import json
import os
import re

from openai import OpenAI

import medical_data

BASE_URL = os.environ.get("QWEN_BASE_URL", "http://localhost:11434/v1")
MODEL = os.environ.get("QWEN_MODEL", "qwen3:4b")
API_KEY = os.environ.get("QWEN_API_KEY", "ollama")  # Ollama ignores the key, but the client needs one
REQUEST_TIMEOUT = float(os.environ.get("QWEN_TIMEOUT", "180"))
MAX_AGENT_STEPS = 6

SYSTEM_PROMPT = """You are Agentic AI Doc, a careful health-information assistant inside the AI Doc web app.

You help a person understand what their symptoms might point to, using your tools. You are not a doctor and you never give a diagnosis, prescription or dosage.

How to work:
1. When the person describes symptoms, call match_symptoms with each symptom in their words. If a description is vague or has no match, ask one short follow-up question instead of guessing.
2. Call assess_urgency on the matched symptom names. If the level is "emergency", start your reply by telling them to seek emergency care now (call local emergency services or go to the nearest hospital), and keep the rest brief.
3. When you have at least two matched symptoms, call predict_condition with the matched names. Treat its output as a statistical hint from a small model trained on a limited dataset, not a diagnosis.
4. Call get_condition_details for the top condition when it helps explain next steps.

How to reply:
- Plain, warm language, short paragraphs or a few bullets, under 200 words.
- Name the likely conditions as possibilities and say what would change the picture.
- You may share precautions, diet and lifestyle tips from the tools. Mention medications only as "commonly discussed treatments to ask a doctor about", never with doses or as instructions.
- Always end by recommending a qualified medical professional for an actual diagnosis.
- If the request is not about health symptoms, say briefly what you can help with."""


# Tools ====================================================================
def match_symptoms(descriptions):
    return medical_data.match_symptoms(descriptions)


def assess_urgency(symptoms):
    known = [s for s in symptoms if s in medical_data.symptoms_dict]
    result = medical_data.assess_urgency(known)
    result["ignored_unknown_symptoms"] = [s for s in symptoms if s not in medical_data.symptoms_dict]
    return result


def predict_condition(symptoms):
    try:
        return {"top_conditions": medical_data.predict_top_conditions(symptoms)}
    except ValueError as exc:
        return {"error": str(exc), "hint": "Call match_symptoms first and use only matched names."}


def get_condition_details(condition):
    details = medical_data.condition_details(condition)
    return details if details is not None else {"error": f"No information found for '{condition}'."}


def _string_list(description):
    return {"type": "array", "items": {"type": "string"}, "description": description}


TOOL_FUNCTIONS = {
    "match_symptoms": (match_symptoms, "descriptions"),
    "assess_urgency": (assess_urgency, "symptoms"),
    "predict_condition": (predict_condition, "symptoms"),
    "get_condition_details": (get_condition_details, "condition"),
}

TOOLS = [
    {"type": "function", "function": {
        "name": "match_symptoms",
        "description": "Map the patient's own words for their symptoms onto the symptom names the prediction model knows.",
        "parameters": {"type": "object", "properties": {
            "descriptions": _string_list('One entry per symptom in the patient\'s words, e.g. ["itchy skin", "rash"].'),
        }, "required": ["descriptions"]},
    }},
    {"type": "function", "function": {
        "name": "assess_urgency",
        "description": "Score how urgent a set of symptoms is and flag any that need emergency care.",
        "parameters": {"type": "object", "properties": {
            "symptoms": _string_list('Symptom names from the "matched" field of match_symptoms, e.g. ["chest_pain"].'),
        }, "required": ["symptoms"]},
    }},
    {"type": "function", "function": {
        "name": "predict_condition",
        "description": "Run the trained SVC model on the symptoms and return the three most likely conditions.",
        "parameters": {"type": "object", "properties": {
            "symptoms": _string_list('Symptom names from the "matched" field of match_symptoms.'),
        }, "required": ["symptoms"]},
    }},
    {"type": "function", "function": {
        "name": "get_condition_details",
        "description": "Look up description, precautions, commonly listed medications, diet and lifestyle tips for a condition.",
        "parameters": {"type": "object", "properties": {
            "condition": {"type": "string", "description": 'Condition name from predict_condition, e.g. "Fungal infection".'},
        }, "required": ["condition"]},
    }},
]


def run_tool(name, arguments):
    """Execute one tool call and return its JSON result (errors are returned, not raised)."""
    if name not in TOOL_FUNCTIONS:
        return json.dumps({"error": f"Unknown tool '{name}'."})
    func, param = TOOL_FUNCTIONS[name]
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else (arguments or {})
    except json.JSONDecodeError:
        return json.dumps({"error": "Tool arguments were not valid JSON."})
    value = args.get(param)
    if param == "condition":
        if not isinstance(value, str) or not value.strip():
            return json.dumps({"error": "Pass a non-empty 'condition' string."})
    else:
        if isinstance(value, str):
            value = [v.strip() for v in value.split(",") if v.strip()]
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            return json.dumps({"error": f"Pass '{param}' as a list of strings."})
    return json.dumps(func(value), ensure_ascii=False)


# Agent loop ===============================================================
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def _clean(text):
    """Qwen3 can include its reasoning in <think> tags; never show that to the patient."""
    return _THINK.sub("", text or "").replace("<think>", "").strip()


def make_client():
    return OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=REQUEST_TIMEOUT, max_retries=1)


def run_agent(history, client=None):
    """Run one agent turn.

    Args:
        history: The conversation so far as [{"role": "user" | "assistant", "content": str}, ...],
            ending with the newest user message.
        client: Optional OpenAI-compatible client (injected in tests).

    Returns:
        {"reply": str, "steps": [{"tool": str, "input": dict}, ...]}
    """
    client = client or make_client()
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += [{"role": m["role"], "content": m["content"]} for m in history]
    steps = []

    for _ in range(MAX_AGENT_STEPS):
        response = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, tool_choice="auto", temperature=0.2,
        )
        message = response.choices[0].message
        tool_calls = message.tool_calls or []
        if not tool_calls:
            reply = _clean(message.content)
            return {"reply": reply or "Sorry, I couldn't work that out. Please describe your symptoms again.",
                    "steps": steps}

        messages.append({
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in tool_calls
            ],
        })
        for call in tool_calls:
            try:
                shown_input = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                shown_input = {"raw": call.function.arguments}
            steps.append({"tool": call.function.name, "input": shown_input})
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": run_tool(call.function.name, call.function.arguments),
            })

    return {"reply": "Sorry, that took too many steps. Please try describing your main symptoms in one message.",
            "steps": steps}
