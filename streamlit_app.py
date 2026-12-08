import json
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000/predict")

with open("encoders.json", encoding="utf-8") as f:
    cfg = json.load(f)
COLUMNS = cfg["columns"]
ENCODERS = cfg["encoders"]

DIAG_CODES = {
    "Circulatoire": "428",
    "Respiratoire": "486",
    "Digestif": "560",
    "Diabete": "250.83",
    "Blessure": "820",
    "Musculo-squelettique": "715",
    "Genito-urinaire": "590",
    "Tumeurs": "150",
    "Autre": "V57",
    "Inconnu": "?",
}

DEFAULTS = {
    "admission_type_id": 1,
    "discharge_disposition_id": 1,
    "admission_source_id": 7,
    "time_in_hospital": 3,
    "num_lab_procedures": 40,
    "num_procedures": 0,
    "num_medications": 15,
    "number_outpatient": 0,
    "number_emergency": 0,
    "number_inpatient": 0,
    "number_diagnoses": 8,
}

MESSAGES = {
    0: ("error", "Réadmission en moins de 30 jours"),
    1: ("warning", "Réadmission après plus de 30 jours"),
    2: ("success", "Pas de réadmission"),
}

st.set_page_config(page_title="Prédiction de réadmission", layout="wide")
st.title("Prédiction de réadmission des patients diabétiques")
st.caption("Interface web pour tester l'API FastAPI : " + API_URL)

with st.form("form_patient"):
    cols = st.columns(3)
    payload = {}
    for i, col in enumerate(COLUMNS):
        with cols[i % 3]:
            if col in ("diag_1", "diag_2", "diag_3"):
                choix = st.selectbox(col, list(DIAG_CODES.keys()), key=col)
                payload[col] = DIAG_CODES[choix]
            elif col in ENCODERS:
                options = ENCODERS[col]
                index = options.index("No") if "No" in options else 0
                payload[col] = st.selectbox(col, options, index=index, key=col)
            else:
                payload[col] = int(
                    st.number_input(col, min_value=0, value=DEFAULTS.get(col, 0), step=1, key=col)
                )
    envoyer = st.form_submit_button("Prédire")

if envoyer:
    try:
        r = requests.post(API_URL, json=payload, timeout=30)
        if r.status_code == 200:
            res = r.json()
            niveau, texte = MESSAGES.get(res["prediction"], ("info", res["message"]))
            getattr(st, niveau)(f"Classe {res['prediction']} : {texte}")
        else:
            st.error(f"Erreur {r.status_code} : {r.text}")
    except Exception as e:
        st.error(f"API injoignable : {e}")
