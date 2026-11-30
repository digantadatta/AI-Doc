# AI Doc

AI Doc is a small Flask web application that predicts a likely disease from a list of symptoms typed by the user, and then shows related information (description, precautions, medications, diets and workout suggestions) taken from CSV files in the repository.

> **Disclaimer:** This is a learning/demo project. It is not a medical device and must not be used for diagnosis or treatment decisions. Always consult a qualified medical professional.

## Features

- Symptom-based disease prediction using a pre-trained scikit-learn SVC model (`models/svc.pkl`, linear kernel).
- The model works on 132 symptom features and predicts one of 41 diseases (see `symptoms_dict` and `diseases_list` in `main.py`).
- For the predicted disease the app displays a description, precautions, medications, diet suggestions and workout suggestions in modal dialogs.
- Basic pages: Home, About, Contact, Developer and Blog (Bootstrap 5 via CDN).
- A Jupyter notebook (`models/Medicine Recommendation System.ipynb`) documenting how the model was trained and compared against other classifiers.

## Tech stack

- Python 3, Flask
- pandas, NumPy
- scikit-learn (model pickled with version 1.3.2)
- Jinja2 templates, Bootstrap 5.3 (loaded from jsDelivr)

## Setup

```bash
git clone https://github.com/digantadatta/AI-Doc.git
cd AI-Doc
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

`scikit-learn` is pinned to `1.3.2` because `models/svc.pkl` was pickled with that version. Python 3.9 to 3.11 is recommended for this version (the notebook metadata shows Python 3.9.12; CI uses 3.11).

## Run

```bash
python main.py
```

Then open http://127.0.0.1:5000. Debug mode is off by default; to enable it for local development set `FLASK_DEBUG=1` first.

### Using the app

Type symptoms into the text box separated by commas, using the exact names the model knows (underscores, lower case), for example:

```
itching,skin_rash,nodal_skin_eruptions
```

The full list of accepted symptom names is the `symptoms_dict` in `main.py`. If a name is not recognised, the page shows an error message instead of a prediction.

## Project structure

```
AI-Doc/
├── main.py                 # Flask app: loads data + model, defines routes
├── requirements.txt
├── datasets/               # CSVs: training data, descriptions, precautions,
│                           #   medications, diets, workouts, symptom severity
├── models/
│   ├── svc.pkl             # trained SVC model
│   └── Medicine Recommendation System.ipynb   # training notebook
├── static/img.png          # logo image
├── templates/              # index, about, contact, developer, blog pages
└── ci-workflow/ci.yml      # CI workflow; move to .github/workflows/ to enable
```

Routes: `/` (home), `/predict` (GET/POST), `/about`, `/contact`, `/developer`, `/blog`.

## Continuous integration

A GitHub Actions workflow is provided in `ci-workflow/ci.yml`. To enable it, move it to `.github/workflows/ci.yml` (`git mv ci-workflow/ci.yml .github/workflows/ci.yml`). It installs the dependencies, byte-compiles `main.py`, runs flake8 for syntax errors/undefined names, and runs a smoke test that loads the app and requests each page and the prediction endpoint.

## Limitations

- Symptoms must be typed with exact names from `symptoms_dict`; there is no autocomplete or fuzzy matching.
- The notebook reports 1.0 accuracy on its hold-out split, which suggests the dataset is easy/clean and the score should not be taken as real-world performance.
- The model can only predict the 41 diseases it was trained on and gives a single prediction without any confidence value.
- `models/svc.pkl` is a pickle: only load it from a source you trust, and keep scikit-learn at the pinned version.
- The Flask development server is used; it is not intended for production deployment.

## License

MIT, see [LICENSE](LICENSE).
