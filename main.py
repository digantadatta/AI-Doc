import os

import openai
from flask import Flask, jsonify, render_template, request

import agent
from medical_data import get_predicted_value, helper

# flask app
app = Flask(__name__)

MAX_HISTORY_MESSAGES = 20
MAX_MESSAGE_CHARS = 2000


# creating routes========================================


@app.route("/")
def index():
    return render_template("index.html")


# Define a route for the home page
@app.route('/predict', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        symptoms = request.form.get('symptoms')
        if not symptoms or symptoms == "Symptoms":
            message = "Please either write symptoms or you have written misspelled symptoms"
            return render_template('index.html', message=message)
        else:

            # Split the user's input into a list of symptoms (assuming they are comma-separated)
            user_symptoms = [s.strip() for s in symptoms.split(',')]
            # Remove any extra characters, if any
            user_symptoms = [symptom.strip("[]' ") for symptom in user_symptoms]
            try:
                predicted_disease = get_predicted_value(user_symptoms)
            except KeyError:
                # at least one symptom is not in the model's vocabulary
                message = "Please either write symptoms or you have written misspelled symptoms"
                return render_template('index.html', message=message)
            dis_des, precautions, medications, rec_diet, workout = helper(predicted_disease)

            my_precautions = []
            for i in precautions[0]:
                my_precautions.append(i)

            return render_template('index.html', predicted_disease=predicted_disease, dis_des=dis_des,
                                   my_precautions=my_precautions, medications=medications, my_diet=rec_diet,
                                   workout=workout)

    return render_template('index.html')


# Agentic AI Doc =========================================
@app.route('/agent')
def agent_page():
    return render_template("agent.html")


def _validate_history(payload):
    """Return (history, error_message)."""
    history = payload.get("messages") if isinstance(payload, dict) else None
    if not isinstance(history, list) or not history:
        return None, "Send a non-empty 'messages' list."
    if len(history) > MAX_HISTORY_MESSAGES:
        return None, f"Conversation too long (max {MAX_HISTORY_MESSAGES} messages). Start a new chat."
    clean = []
    for m in history:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            return None, "Each message needs a role of 'user' or 'assistant'."
        content = m.get("content")
        if not isinstance(content, str) or not content.strip():
            return None, "Each message needs non-empty text content."
        if len(content) > MAX_MESSAGE_CHARS:
            return None, f"Messages are limited to {MAX_MESSAGE_CHARS} characters."
        clean.append({"role": m["role"], "content": content.strip()})
    if clean[0]["role"] != "user" or clean[-1]["role"] != "user":
        return None, "The conversation must start and end with a user message."
    return clean, None


@app.route('/api/agent', methods=['POST'])
def agent_api():
    history, error = _validate_history(request.get_json(silent=True))
    if error:
        return jsonify({"error": error}), 400
    try:
        result = agent.run_agent(history)
    except openai.APITimeoutError:
        return jsonify({"error": "Qwen took too long to answer. Please try again."}), 504
    except openai.APIConnectionError:
        return jsonify({"error": "Could not reach the Qwen model. Start Ollama (or set QWEN_BASE_URL) and try again."}), 503
    except openai.NotFoundError:
        return jsonify({"error": f"Model '{agent.MODEL}' was not found. Run 'ollama pull {agent.MODEL}' or set QWEN_MODEL."}), 503
    except openai.AuthenticationError:
        return jsonify({"error": "The Qwen endpoint rejected the API key. Check QWEN_API_KEY."}), 503
    except openai.RateLimitError:
        return jsonify({"error": "The AI agent is busy right now. Please try again in a minute."}), 429
    except openai.APIStatusError as exc:
        app.logger.warning("Qwen API error %s", exc.status_code)
        return jsonify({"error": "The AI service returned an error. Please try again."}), 502
    return jsonify(result)


# about view funtion and path
@app.route('/about')
def about():
    return render_template("about.html")


# contact view funtion and path
@app.route('/contact')
def contact():
    return render_template("contact.html")


# developer view funtion and path
@app.route('/developer')
def developer():
    return render_template("developer.html")


# about view funtion and path
@app.route('/blog')
def blog():
    return render_template("blog.html")


if __name__ == '__main__':
    # Debug mode exposes the Werkzeug debugger; enable it only locally,
    # e.g. by setting FLASK_DEBUG=1 before running.
    app.run(debug=os.environ.get('FLASK_DEBUG', '0') == '1')
