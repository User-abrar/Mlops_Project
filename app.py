import json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

MODEL_PATH = "model.joblib"

app = FastAPI(title="API Prédiction Réadmission")

model = joblib.load(MODEL_PATH)
print("Model loaded from", MODEL_PATH)

with open("encoders.json", encoding="utf-8") as f:
    _cfg = json.load(f)
COLUMNS = _cfg["columns"]
ENCODERS = _cfg["encoders"]

MESSAGES = {
    0: "Réadmission en moins de 30 jours",
    1: "Réadmission après plus de 30 jours",
    2: "Pas de réadmission",
}


def groupe_diagnostic(code):
    if code is None or code == "?" or pd.isnull(code):
        return "Inconnu"
    code = str(code)
    if code.startswith(("V", "E")):
        return "Autre"
    n = float(code)
    if 390 <= n <= 459 or n == 785:
        return "Circulatoire"
    if 460 <= n <= 519 or n == 786:
        return "Respiratoire"
    if 520 <= n <= 579 or n == 787:
        return "Digestif"
    if int(n) == 250:
        return "Diabete"
    if 800 <= n <= 999:
        return "Blessure"
    if 710 <= n <= 739:
        return "Musculo-squelettique"
    if 580 <= n <= 629 or n == 788:
        return "Genito-urinaire"
    if 140 <= n <= 239:
        return "Tumeurs"
    return "Autre"


def encode_value(col, value):
    classes = ENCODERS[col]
    if col in ("diag_1", "diag_2", "diag_3"):
        value = groupe_diagnostic(value)
    elif value is None or value == "?":
        value = "Inconnu"
    value = str(value)
    if value not in classes:
        raise ValueError(f"Valeur '{value}' inconnue pour '{col}'. Valeurs possibles : {classes}")
    return classes.index(value)


@app.post("/predict")
def predict(features: dict):
    try:
        missing = [c for c in COLUMNS if c not in features]
        if missing:
            raise ValueError(f"Colonnes manquantes : {missing}")
        row = {}
        for col in COLUMNS:
            row[col] = encode_value(col, features[col]) if col in ENCODERS else features[col]
        X = pd.DataFrame([row])[COLUMNS]
        prediction = int(model.predict(X)[0])
        return {
            "prediction": prediction,
            "message": MESSAGES.get(prediction, "Classe inconnue"),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
