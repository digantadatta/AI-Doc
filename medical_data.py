"""Datasets, the trained SVC model and helper functions shared by the web app and the agent."""
import ast
import difflib
import os
import pickle

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _path(*parts):
    return os.path.join(BASE_DIR, *parts)


# Datasets ===============================================================
sym_des = pd.read_csv(_path("datasets", "symtoms_df.csv"))
precautions = pd.read_csv(_path("datasets", "precautions_df.csv"))
workout = pd.read_csv(_path("datasets", "workout_df.csv"))
description = pd.read_csv(_path("datasets", "description.csv"))
medications = pd.read_csv(_path("datasets", "medications.csv"))
diets = pd.read_csv(_path("datasets", "diets.csv"))
severity = pd.read_csv(_path("datasets", "Symptom-severity.csv"))

# Model ==================================================================
with open(_path("models", "svc.pkl"), "rb") as f:
    svc = pickle.load(f)

symptoms_dict = {'itching': 0, 'skin_rash': 1, 'nodal_skin_eruptions': 2, 'continuous_sneezing': 3, 'shivering': 4, 'chills': 5, 'joint_pain': 6, 'stomach_pain': 7, 'acidity': 8, 'ulcers_on_tongue': 9, 'muscle_wasting': 10, 'vomiting': 11, 'burning_micturition': 12, 'spotting_ urination': 13, 'fatigue': 14, 'weight_gain': 15, 'anxiety': 16, 'cold_hands_and_feets': 17, 'mood_swings': 18, 'weight_loss': 19, 'restlessness': 20, 'lethargy': 21, 'patches_in_throat': 22, 'irregular_sugar_level': 23, 'cough': 24, 'high_fever': 25, 'sunken_eyes': 26, 'breathlessness': 27, 'sweating': 28, 'dehydration': 29, 'indigestion': 30, 'headache': 31, 'yellowish_skin': 32, 'dark_urine': 33, 'nausea': 34, 'loss_of_appetite': 35, 'pain_behind_the_eyes': 36, 'back_pain': 37, 'constipation': 38, 'abdominal_pain': 39, 'diarrhoea': 40, 'mild_fever': 41, 'yellow_urine': 42, 'yellowing_of_eyes': 43, 'acute_liver_failure': 44, 'fluid_overload': 45, 'swelling_of_stomach': 46, 'swelled_lymph_nodes': 47, 'malaise': 48, 'blurred_and_distorted_vision': 49, 'phlegm': 50, 'throat_irritation': 51, 'redness_of_eyes': 52, 'sinus_pressure': 53, 'runny_nose': 54, 'congestion': 55, 'chest_pain': 56, 'weakness_in_limbs': 57, 'fast_heart_rate': 58, 'pain_during_bowel_movements': 59, 'pain_in_anal_region': 60, 'bloody_stool': 61, 'irritation_in_anus': 62, 'neck_pain': 63, 'dizziness': 64, 'cramps': 65, 'bruising': 66, 'obesity': 67, 'swollen_legs': 68, 'swollen_blood_vessels': 69, 'puffy_face_and_eyes': 70, 'enlarged_thyroid': 71, 'brittle_nails': 72, 'swollen_extremeties': 73, 'excessive_hunger': 74, 'extra_marital_contacts': 75, 'drying_and_tingling_lips': 76, 'slurred_speech': 77, 'knee_pain': 78, 'hip_joint_pain': 79, 'muscle_weakness': 80, 'stiff_neck': 81, 'swelling_joints': 82, 'movement_stiffness': 83, 'spinning_movements': 84, 'loss_of_balance': 85, 'unsteadiness': 86, 'weakness_of_one_body_side': 87, 'loss_of_smell': 88, 'bladder_discomfort': 89, 'foul_smell_of urine': 90, 'continuous_feel_of_urine': 91, 'passage_of_gases': 92, 'internal_itching': 93, 'toxic_look_(typhos)': 94, 'depression': 95, 'irritability': 96, 'muscle_pain': 97, 'altered_sensorium': 98, 'red_spots_over_body': 99, 'belly_pain': 100, 'abnormal_menstruation': 101, 'dischromic _patches': 102, 'watering_from_eyes': 103, 'increased_appetite': 104, 'polyuria': 105, 'family_history': 106, 'mucoid_sputum': 107, 'rusty_sputum': 108, 'lack_of_concentration': 109, 'visual_disturbances': 110, 'receiving_blood_transfusion': 111, 'receiving_unsterile_injections': 112, 'coma': 113, 'stomach_bleeding': 114, 'distention_of_abdomen': 115, 'history_of_alcohol_consumption': 116, 'fluid_overload.1': 117, 'blood_in_sputum': 118, 'prominent_veins_on_calf': 119, 'palpitations': 120, 'painful_walking': 121, 'pus_filled_pimples': 122, 'blackheads': 123, 'scurring': 124, 'skin_peeling': 125, 'silver_like_dusting': 126, 'small_dents_in_nails': 127, 'inflammatory_nails': 128, 'blister': 129, 'red_sore_around_nose': 130, 'yellow_crust_ooze': 131}
diseases_list = {15: 'Fungal infection', 4: 'Allergy', 16: 'GERD', 9: 'Chronic cholestasis', 14: 'Drug Reaction', 33: 'Peptic ulcer diseae', 1: 'AIDS', 12: 'Diabetes ', 17: 'Gastroenteritis', 6: 'Bronchial Asthma', 23: 'Hypertension ', 30: 'Migraine', 7: 'Cervical spondylosis', 32: 'Paralysis (brain hemorrhage)', 28: 'Jaundice', 29: 'Malaria', 8: 'Chicken pox', 11: 'Dengue', 37: 'Typhoid', 40: 'hepatitis A', 19: 'Hepatitis B', 20: 'Hepatitis C', 21: 'Hepatitis D', 22: 'Hepatitis E', 3: 'Alcoholic hepatitis', 36: 'Tuberculosis', 10: 'Common Cold', 34: 'Pneumonia', 13: 'Dimorphic hemmorhoids(piles)', 18: 'Heart attack', 39: 'Varicose veins', 26: 'Hypothyroidism', 24: 'Hyperthyroidism', 25: 'Hypoglycemia', 31: 'Osteoarthristis', 5: 'Arthritis', 0: '(vertigo) Paroymsal  Positional Vertigo', 2: 'Acne', 38: 'Urinary tract infection', 35: 'Psoriasis', 27: 'Impetigo'}

# Symptoms that should always prompt urgent, in-person medical care.
RED_FLAG_SYMPTOMS = {
    'chest_pain', 'breathlessness', 'coma', 'altered_sensorium', 'slurred_speech',
    'weakness_of_one_body_side', 'stomach_bleeding', 'bloody_stool', 'blood_in_sputum',
    'acute_liver_failure', 'fast_heart_rate', 'palpitations', 'loss_of_balance',
}

_SEVERITY_WEIGHTS = {
    str(row.Symptom).strip(): int(row.weight) for row in severity.itertuples(index=False)
}


def readable(symptom):
    """Turn a model symptom key such as 'skin_rash' into 'skin rash'."""
    return " ".join(symptom.replace("_", " ").split())


_READABLE_TO_KEY = {readable(k): k for k in symptoms_dict}


# Original web-app helpers ===============================================
def helper(dis):
    desc = description[description['Disease'] == dis]['Description']
    desc = " ".join([w for w in desc])

    pre = precautions[precautions['Disease'] == dis][['Precaution_1', 'Precaution_2', 'Precaution_3', 'Precaution_4']]
    pre = [col for col in pre.values]

    med = medications[medications['Disease'] == dis]['Medication']
    med = [med for med in med.values]

    die = diets[diets['Disease'] == dis]['Diet']
    die = [die for die in die.values]

    wrkout = workout[workout['disease'] == dis]['workout']

    return desc, pre, med, die, wrkout


def get_predicted_value(patient_symptoms):
    """Predict a single disease. Raises KeyError for a symptom outside the model's vocabulary."""
    input_vector = np.zeros(len(symptoms_dict))
    for item in patient_symptoms:
        input_vector[symptoms_dict[item]] = 1
    return diseases_list[svc.predict([input_vector])[0]]


# Helpers used by the agent ==============================================
def match_symptoms(descriptions, cutoff=0.6):
    """Map free-text symptom descriptions to the model's symptom keys.

    Returns a list of {"input", "matched", "alternatives"} dicts; "matched" is None when
    nothing is close enough.
    """
    results = []
    readable_names = list(_READABLE_TO_KEY)
    for text in descriptions:
        query = readable(str(text).strip().lower())
        if query.replace(" ", "_") in symptoms_dict:
            results.append({"input": text, "matched": query.replace(" ", "_"), "alternatives": []})
            continue
        close = difflib.get_close_matches(query, readable_names, n=4, cutoff=cutoff)
        # Also catch inputs that are contained in a symptom name, e.g. "rash" -> "skin rash".
        contained = [name for name in readable_names if query and query in name and name not in close]
        candidates = [_READABLE_TO_KEY[name] for name in close + contained][:4]
        results.append({
            "input": text,
            "matched": candidates[0] if candidates else None,
            "alternatives": candidates[1:],
        })
    return results


def predict_top_conditions(symptom_keys, top_k=3):
    """Rank the most likely conditions for a list of known symptom keys.

    Raises ValueError if any key is not in the model's vocabulary.
    """
    unknown = [s for s in symptom_keys if s not in symptoms_dict]
    if unknown:
        raise ValueError(f"Unknown symptoms: {', '.join(unknown)}")
    if not symptom_keys:
        raise ValueError("At least one symptom is required")
    vector = np.zeros(len(symptoms_dict))
    for key in symptom_keys:
        vector[symptoms_dict[key]] = 1
    scores = svc.decision_function([vector])[0]
    order = np.argsort(scores)[::-1][:top_k]
    return [
        {"condition": diseases_list[int(svc.classes_[i])].strip(), "score": round(float(scores[i]), 3)}
        for i in order
    ]


def _as_list(value):
    """The diet and medication columns store Python-style list strings."""
    try:
        parsed = ast.literal_eval(value)
        return [str(v) for v in parsed] if isinstance(parsed, (list, tuple)) else [str(parsed)]
    except (ValueError, SyntaxError):
        return [str(value)]


def _find_condition(name):
    known = {d.strip().lower(): d for d in description['Disease']}
    key = str(name).strip().lower()
    if key in known:
        return known[key]
    close = difflib.get_close_matches(key, list(known), n=1, cutoff=0.7)
    return known[close[0]] if close else None


def condition_details(name):
    """Description, precautions, commonly listed medications, diet and lifestyle tips for a condition."""
    disease = _find_condition(name)
    if disease is None:
        return None
    desc, pre, med, die, wrk = helper(disease)
    precaution_list = [str(p) for p in (pre[0] if len(pre) else []) if isinstance(p, str) and p.strip()]
    return {
        "condition": disease.strip(),
        "description": desc,
        "precautions": precaution_list,
        "medications_commonly_listed": [m for v in med for m in _as_list(v)],
        "diet": [d for v in die for d in _as_list(v)],
        "lifestyle": [str(w) for w in wrk.values],
    }


def assess_urgency(symptom_keys):
    """Score symptom severity with the dataset weights and flag symptoms that need urgent care."""
    weights = {k: _SEVERITY_WEIGHTS.get(k, 0) for k in symptom_keys}
    red_flags = sorted(k for k in symptom_keys if k in RED_FLAG_SYMPTOMS)
    total = sum(weights.values())
    if red_flags:
        level = "emergency"
    elif total >= 15 or any(w >= 6 for w in weights.values()):
        level = "see_doctor_soon"
    else:
        level = "self_care_and_monitor"
    return {"level": level, "severity_score": total, "red_flags": red_flags, "weights": weights}
