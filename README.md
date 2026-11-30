# Agentic AI Doc

Agentic AI Doc is a Flask web application with two ways to explore what a set of symptoms might point to:

- **AI agent chat (`/agent`)**: describe your symptoms in plain words. A Qwen-powered agent asks follow-up questions, checks how urgent the symptoms are, runs the trained prediction model and explains the results.
- **Classic predictor (`/`)**: type symptom names and get a single prediction with description, precautions, medications, diets and workout suggestions from the CSV files in the repository.

> **Disclaimer:** This is a learning/demo project. It is not a medical device and must not be used for diagnosis or treatment decisions. Always consult a qualified medical professional, and call your local emergency number in an emergency.

## How the agent works

```
 patient message
       │
       ▼
 Qwen (qwen3:4b via Ollama) ── agent loop with tool calling ────────────┐
       │ decides which tools to call, in what order                       │
       ▼                                                                  │
 ┌──────────────────────┐  ┌─────────────────┐  ┌───────────────────┐  ┌────────────────────────┐
 │ match_symptoms       │  │ assess_urgency  │  │ predict_condition │  │ get_condition_details  │
 │ free text → model    │  │ severity score  │  │ SVC model, top 3  │  │ description, diet,     │
 │ symptom names (fuzzy)│  │ + red flags     │  │ conditions        │  │ precautions, lifestyle │
 └──────────────────────┘  └─────────────────┘  └───────────────────┘  └────────────────────────┘
       │                                                                  │
       └──────────── results go back to Qwen,   which writes the reply  ◄──┘
```

- The tools are plain Python functions in `agent.py` over the datasets and model in `medical_data.py`. Nothing medical is invented by the model: predictions come from the SVC model and details from the CSVs.
- The system prompt makes the agent check urgency first, lead with emergency guidance when a red-flag symptom appears (chest pain, breathlessness, slurred speech and others), avoid diagnoses and doses, and always recommend a doctor.
- Each chat reply shows the tools the agent called, so you can see its reasoning steps.
- The agent loop is capped at 6 steps per turn. Qwen's internal `<think>` reasoning is stripped before the reply is shown.
- Qwen is reached through an OpenAI-compatible chat API: a local Ollama server by default, or any hosted Qwen endpoint.

## Features

- Agent chat with follow-up questions, urgency triage and plain-language explanations.
- Fuzzy symptom matching ("itchy skin", "high temperature") onto the model's 132 symptom names.
- Top-3 ranked conditions from the SVC model's decision scores, instead of a single answer.
- Classic symptom-based prediction using the pre-trained scikit-learn SVC model (`models/svc.pkl`, linear kernel, 41 diseases).
- Basic pages: Home, About, Contact, Developer and Blog (Bootstrap 5 via CDN).
- A Jupyter notebook (`models/Medicine Recommendation System.ipynb`) documenting how the model was trained.

## Tech stack

- Python 3, Flask
- Qwen 3 (default `qwen3:4b`) served by Ollama, called with the OpenAI Python client (tool calling)
- pandas, NumPy, scikit-learn (model pickled with version 1.3.2)
- Jinja2 templates, Bootstrap 5.3 (loaded from jsDelivr)

## Setup

```bash
git clone https://github.com/digantadatta/AI-Doc.git
cd AI-Doc
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

`scikit-learn` is pinned to `1.3.2` because `models/svc.pkl` was pickled with that version. Python 3.10 or 3.11 is recommended (CI uses 3.11).

### Configure the agent (Qwen)

The agent runs on Qwen through [Ollama](https://ollama.com/) by default, so it works offline and needs no API key:

```bash
ollama pull qwen3:4b
ollama serve        # skip if the Ollama app is already running
```

To use another Qwen model or a hosted Qwen API instead, set these environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `QWEN_BASE_URL` | `http://localhost:11434/v1` | Any OpenAI-compatible endpoint serving Qwen |
| `QWEN_MODEL` | `qwen3:4b` | Model name on that endpoint |
| `QWEN_API_KEY` | `ollama` | API key (Ollama ignores it) |
| `QWEN_TIMEOUT` | `180` | Seconds to wait for one model call |

If the model isn't reachable, the classic predictor still works and the agent page explains what to start.
## Run

```bash
python main.py
```

Then open http://127.0.0.1:5000 (classic predictor) or http://127.0.0.1:5000/agent (agent chat). Debug mode is off by default; to enable it for local development set `FLASK_DEBUG=1` first.

### Classic predictor input

Type symptoms separated by commas, using the exact names the model knows (underscores, lower case), for example:

```
itching,skin_rash,nodal_skin_eruptions
```

The full list of accepted names is `symptoms_dict` in `medical_data.py`.

## Project structure

```
AI-Doc/
├── main.py                 # Flask app: routes for pages, /predict and /api/agent
├── agent.py                # Qwen agent: system prompt, tools, agent loop
├── medical_data.py         # datasets, SVC model, matching/prediction/urgency helpers
├── requirements.txt
├── datasets/               # CSVs: training data, descriptions, precautions,
│                           #   medications, diets, workouts, symptom severity
├── models/
│   ├── svc.pkl             # trained SVC model
│   └── Medicine Recommendation System.ipynb
├── static/img.png          # logo image
├── templates/              # index, agent, about, contact, developer, blog pages
├── tests/test_agent.py     # tool, agent-loop and endpoint tests (no API calls)
└── .github/workflows/ci.yml
```

Routes: `/` (home), `/predict` (GET/POST), `/agent` (chat page), `/api/agent` (POST JSON `{"messages": [...]}`), `/about`, `/contact`, `/developer`, `/blog`.

## Tests and CI

```bash
pip install pytest
pytest
```

The tests cover the helpers, the tools, the agent loop (with a fake Qwen client) and the API endpoint, and never call a real model. GitHub Actions (`.github/workflows/ci.yml`) also byte-compiles the code, runs flake8 and a smoke test of every page.

## Limitations

- The model was trained on a small, clean dataset (the notebook reports 1.0 accuracy on its hold-out split), so its predictions are hints, not real-world diagnoses. It only knows 41 diseases.
- The urgency check is a simple rule set (dataset severity weights plus a list of red-flag symptoms), not a clinical triage tool.
- A 4B model running on a CPU is slow (often 20 to 60 seconds per turn) and can make mistakes with tool calls; a GPU or a larger Qwen model helps. The conversation is limited to 20 messages.
- `models/svc.pkl` is a pickle: only load it from a source you trust, and keep scikit-learn at the pinned version.
- The Flask development server is used; it is not intended for production deployment.

## License

MIT, see [LICENSE](LICENSE).
