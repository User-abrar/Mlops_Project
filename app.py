import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

MODEL_PATH = "model.joblib"

app = FastAPI(title="API Prédiction Réadmission")

model = joblib.load(MODEL_PATH)
print("Model loaded from", MODEL_PATH)

MESSAGES = {
    0: "Réadmission en moins de 30 jours",
    1: "Réadmission après plus de 30 jours",
    2: "Pas de réadmission",
}


@app.post("/predict")
def predict(features: dict):
    try:
        X = pd.DataFrame([features])
        prediction = int(model.predict(X)[0])
        return {
            "prediction": prediction,
            "message": MESSAGES.get(prediction, "Classe inconnue"),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
