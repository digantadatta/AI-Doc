"""Agentic AI Doc: a Claude agent that talks with the patient and uses the trained model as tools.

The agent loop runs on the Claude Messages API tool runner. Each tool is a plain Python
function over the local datasets and the SVC model in ``medical_data``.
"""
import json
import os

import anthropic
from anthropic import beta_tool

import medical_data

MODEL = os.environ.get("AIDOC_MODEL", "claude-opus-5-5")
MAX_TOKENS = 16000
MAX_AGENT_STEPS = 8

SYSTEM_PROMPT = """You are Agentic AI Doc, a careful health-information assistant inside the AI Doc web app.

You help a person understand what their symptoms might point to, using the tools below. You are not a doctor and you never give a diagnosis, prescription or dosage.

How to work:
1. If the person has described symptoms, call match_symptoms to map their words onto the model's symptom vocabulary. If a description is vague or has no match, ask one short follow-up question instead of guessing.
2. Always call assess_urgency on the matched symptoms before anything else is said about conditions. If the level is "emergency", lead your reply with a clear instruction to seek emergency care now (call local emergency services or go to the nearest hospital), and keep the rest brief.
3. When you have at least two matched symptoms, call predict_condition. Treat its output as a statistical hint from a small model trained on a limited dataset, not as a diagnosis.
4. Call get_condition_details for the top condition when it helps the person understand next steps.

How to reply:
- Plain, warm language, short paragraphs or a few bullets. Under 250 words.
- Name the most likely conditions as possibilities, say how confident the model looks, and say what would change the picture.
- Precautions, diet and lifestyle tips from the tools can be shared. Medications from the tools may only be mentioned as "commonly discussed treatments to ask a doctor about", never with doses or as instructions.
- Always end by recommending a qualified medical professional for an actual diagnosis.
- If the request is not about health symptoms, say briefly what you can help with."""


def _json(data):
    return json.dumps(data, ensure_ascii=False)


@beta_tool
def match_symptoms(descriptions: list[str]) -> str:
    """Map the patient's own words for their symptoms onto the symptom names the prediction model knows.

    Args:
        descriptions: One entry per symptom, in the patient's words, e.g. ["itchy skin", "rash", "high temperature"].
    """
    return _json(medical_data.match_symptoms(descriptions))


@beta_tool
def assess_urgency(symptoms: list[str]) -> str:
    """Score how urgent a set of symptoms is and flag any that need emergency care.

    Args:
        symptoms: Symptom names exactly as returned in the "matched" field of match_symptoms, e.g. ["chest_pain", "sweating"].
    """
    known = [s for s in symptoms if s in medical_data.symptoms_dict]
    result = medical_data.assess_urgency(known)
    result["ignored_unknown_symptoms"] = [s for s in symptoms if s not in medical_data.symptoms_dict]
    return _json(result)


@beta_tool
def predict_condition(symptoms: list[str]) -> str:
    """Run the trained SVC model on the symptoms and return the three most likely conditions with model scores.

    Args:
        symptoms: Symptom names exactly as returned in the "matched" field of match_symptoms.
    """
    try:
        return _json({"top_conditions": medical_data.predict_top_conditions(symptoms)})
    except ValueError as exc:
        return _json({"error": str(exc), "hint": "Call match_symptoms first and use only matched names."})


@beta_tool
def get_condition_details(condition: str) -> str:
    """Look up the description, precautions, commonly listed medications, diet and lifestyle tips for a condition.

    Args:
        condition: Condition name as returned by predict_condition, e.g. "Fungal infection".
    """
    details = medical_data.condition_details(condition)
    if details is None:
        return _json({"error": f"No information found for '{condition}'."})
    return _json(details)


TOOLS = [match_symptoms, assess_urgency, predict_condition, get_condition_details]

REFUSAL_REPLY = (
    "I can't help with that request. If you're worried about your health, please contact "
    "a doctor or your local emergency services."
)


class AgentNotConfigured(RuntimeError):
    """No Claude credentials are available (ANTHROPIC_API_KEY is not set)."""


def _text_of(message):
    return "\n\n".join(b.text for b in message.content if getattr(b, "type", None) == "text").strip()


def run_agent(history, client=None):
    """Run one agent turn.

    Args:
        history: The conversation so far as [{"role": "user" | "assistant", "content": str}, ...],
            ending with the newest user message.
        client: Optional Anthropic client (injected in tests).

    Returns:
        {"reply": str, "steps": [{"tool": str, "input": dict}, ...]}
    """
    client = client or anthropic.Anthropic()
    runner = client.beta.messages.tool_runner(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        tools=TOOLS,
        messages=[{"role": m["role"], "content": m["content"]} for m in history],
        output_config={"effort": "medium"},
        # Server-side fallback: if the model declines for policy reasons, the API retries on
        # its default fallback model inside the same call.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        max_iterations=MAX_AGENT_STEPS,
    )

    steps = []
    final = None
    try:
        for message in runner:
            final = message
            for block in message.content:
                if getattr(block, "type", None) == "tool_use":
                    steps.append({"tool": block.name, "input": block.input})
    except TypeError as exc:
        # The SDK raises TypeError when it finds no API key, auth token or profile.
        if "authentication" in str(exc).lower():
            raise AgentNotConfigured(str(exc)) from exc
        raise

    if final is None:
        return {"reply": "Sorry, I couldn't generate a response. Please try again.", "steps": steps}
    if final.stop_reason == "refusal":
        return {"reply": REFUSAL_REPLY, "steps": steps}

    reply = _text_of(final)
    if not reply:
        reply = "Sorry, I couldn't finish working that out. Please try rephrasing your symptoms."
    return {"reply": reply, "steps": steps}
