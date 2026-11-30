# Agentic AI Doc

Agentic AI Doc is a Flask web application with two ways to explore what a set of symptoms might point to:

- **AI agent chat (`/agent`)**: describe your symptoms in plain words. A Claude-powered agent asks follow-up questions, checks how urgent the symptoms are, runs the trained prediction model and explains the results.
- **Classic predictor (`/`)**: type symptom names and get a single prediction with description, precautions, medications, diets and workout suggestions from the CSV files in the repository.

> **Disclaimer:** This is a learning/demo project. It is not a medical device and must not be used for diagnosis or treatment decisions. Always consult a qualified medical professional, and call your local emergency number in an emergency.

## How the agent works

```
 patient message
       │
       ▼
 Claude (claude-opus-5-5) ── agent loop via the Anthropic tool runner ──┐
       │ decides which tools to call, in what order                       │
       ▼                                                                  │
 ┌──────────────────────┐  ┌─────────────────┐  ┌───────────────────┐  ┌────────────────────────┐
 │ match_symptoms       │  │ assess_urgency  │  │ predict_condition │  │ get_condition_details  │
 │ free text → model    │  │ severity score  │  │ SVC model, top 3  │  │ description, diet,     │
 │ symptom names (fuzzy)│  │ + red flags     │  │ conditions        │  │ precautions, lifestyle │
 └──────────────────────┘  └─────────────────┘  └───────────────────┘  └────────────────────────┘
       │                                                                  │
       └──────────── results go back to Claude, which writes the reply ◄──┘
```

- The tools are plain Python functions in `agent.py` over the datasets and model in `medical_data.py`. Nothing medical is invented by the model: predictions come from the SVC model and details from the CSVs.
- The system prompt makes the agent check urgency first, lead with emergency guidance when a red-flag symptom appears (chest pain, breathlessness, slurred speech and others), avoid diagnoses and doses, and always recommend a doctor.
- Each chat reply shows the tools the agent called, so you can see its reasoning steps.
- The agent loop is capped at 8 steps per turn. Server-side refusal fallbacks are enabled so a policy decline is retried on the API's default fallback model.

## Features

- Agent chat with follow-up questions, urgency triage and plain-language explanations.
- Fuzzy symptom matching ("itchy skin", "high temperature") onto the model's 132 symptom names.
- Top-3 ranked conditions from the SVC model's decision scores, instead of a single answer.
- Classic symptom-based prediction using the pre-trained scikit-learn SVC model (`models/svc.pkl`, linear kernel, 41 diseases).
- Basic pages: Home, About, Contact, Developer and Blog (Bootstrap 5 via CDN).
- A Jupyter notebook (`models/Medicine Recommendation System.ipynb`) documenting how the model was trained.

## Tech stack

- Python 3, Flask
- Anthropic Python SDK (Claude Messages API, tool runner)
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

### Configure the agent

The agent needs a Claude API key from the [Claude Console](https://platform.claude.com/):

```bash
# macOS/Linux
export ANTHROPIC_API_KEY=your-key
# Windows PowerShell
$env:ANTHROPIC_API_KEY = "your-key"
```

Optional: set `AIDOC_MODEL` to use a different Claude model (default `claude-opus-5-5`).

Without a key the classic predictor still works, and the agent page shows a "not configured" message.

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
├── agent.py                # Claude agent: system prompt, tools, agent loop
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

The tests cover the helpers, the tools, the agent loop (with a fake Claude client) and the API endpoint, and never call the real API. GitHub Actions (`.github/workflows/ci.yml`) also byte-compiles the code, runs flake8 and a smoke test of every page.

## Limitations

- The model was trained on a small, clean dataset (the notebook reports 1.0 accuracy on its hold-out split), so its predictions are hints, not real-world diagnoses. It only knows 41 diseases.
- The urgency check is a simple rule set (dataset severity weights plus a list of red-flag symptoms), not a clinical triage tool.
- Each agent turn calls the Claude API and costs tokens; the conversation is limited to 20 messages.
- `models/svc.pkl` is a pickle: only load it from a source you trust, and keep scikit-learn at the pinned version.
- The Flask development server is used; it is not intended for production deployment.

## License

MIT, see [LICENSE](LICENSE).
