import os

import streamlit as st

from app.schemas import AdviceRequest, PatientData
from app.services.advice_service import AdviceService
from app.services.disease_model import DiseaseModelService
from app.services.risk_model import RiskModelService


def load_secrets_into_env() -> None:
    for key in ("OPENROUTER_API_KEY", "OPENROUTER_MODEL", "HF_SYMPTOM_MODEL"):
        try:
            value = st.secrets.get(key)
        except Exception:
            value = None
        if value:
            os.environ[key] = str(value)


@st.cache_resource
def get_services():
    return RiskModelService(), DiseaseModelService(), AdviceService()


load_secrets_into_env()
risk_service, disease_service, advice_service = get_services()

st.set_page_config(
    page_title="MediAssist AI",
    page_icon="+",
    layout="wide",
)

st.title("MediAssist AI")
st.caption("Assistant educatif d'orientation medicale a partir de donnees structurees et de symptomes.")

with st.sidebar:
    st.header("Precaution")
    st.info(
        "Cette application ne pose pas de diagnostic definitif, ne prescrit pas de medicaments "
        "et ne remplace pas un professionnel de sante."
    )
    st.markdown("**Modules IA**")
    st.write("1. Modele MLP local : malade / non malade")
    st.write("2. Modele open source ou fallback symptomes")
    st.write("3. OpenRouter ou reponse prudente locale")

left, right = st.columns([1.05, 0.95], gap="large")

with left:
    st.subheader("Donnees patient")
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=0, max_value=120, value=58)
        sex = st.selectbox("Sexe", options=[1, 0], format_func=lambda value: "Homme" if value == 1 else "Femme")
        chest_pain_type = st.selectbox(
            "Type de douleur thoracique",
            options=[0, 1, 2, 3],
            index=2,
            format_func=lambda value: {
                0: "Aucune / typique faible",
                1: "Atypique",
                2: "Non angineuse",
                3: "Asymptomatique",
            }[value],
        )
        resting_bp = st.number_input("Tension arterielle au repos", min_value=60, max_value=260, value=145)

    with col2:
        cholesterol = st.number_input("Cholesterol", min_value=80, max_value=700, value=245)
        fasting_blood_sugar = st.selectbox(
            "Glycemie a jeun",
            options=[0, 1],
            index=1,
            format_func=lambda value: "Elevee" if value == 1 else "Normale",
        )
        rest_ecg = st.selectbox(
            "Resultat ECG",
            options=[0, 1, 2],
            index=1,
            format_func=lambda value: {
                0: "Normal",
                1: "Anomalie ST-T",
                2: "Hypertrophie possible",
            }[value],
        )
        max_heart_rate = st.number_input("Frequence cardiaque maximale", min_value=60, max_value=230, value=135)

    st.subheader("Symptomes")
    symptoms = st.text_area(
        "Description des symptomes",
        value="I have fever, cough, headache and fatigue",
        height=130,
    )

    analyze = st.button("Analyser", type="primary", use_container_width=True)

with right:
    st.subheader("Resultats")
    risk_box = st.empty()
    disease_box = st.empty()
    advice_box = st.empty()

if analyze:
    patient = PatientData(
        age=int(age),
        sex=int(sex),
        chest_pain_type=int(chest_pain_type),
        resting_bp=float(resting_bp),
        cholesterol=float(cholesterol),
        fasting_blood_sugar=int(fasting_blood_sugar),
        rest_ecg=int(rest_ecg),
        max_heart_rate=float(max_heart_rate),
    )

    with st.spinner("Analyse en cours..."):
        risk = risk_service.predict(patient)
        disease = disease_service.predict(symptoms)
        advice = advice_service.generate(
            AdviceRequest(
                risk_prediction=risk.prediction,
                risk_probability=risk.probability,
                predicted_disease=disease.predicted_disease,
                symptoms=symptoms,
            )
        )

    with risk_box.container(border=True):
        st.markdown("### IA classique")
        st.metric("Prediction", risk.prediction, f"{risk.probability * 100:.0f} %")
        st.caption(f"Modele : {risk.model}")

    with disease_box.container(border=True):
        st.markdown("### IA open source")
        st.metric("Maladie probable", disease.predicted_disease, f"{disease.confidence * 100:.0f} %")
        st.caption(f"Modele : {disease.model}")

    with advice_box.container(border=True):
        st.markdown("### Explication et conseils generaux")
        st.write(advice.message)
        st.caption(f"Fournisseur : {advice.provider}")
else:
    with risk_box.container(border=True):
        st.markdown("### IA classique")
        st.write("Prediction malade / non malade en attente.")

    with disease_box.container(border=True):
        st.markdown("### IA open source")
        st.write("Prediction de maladie a partir des symptomes en attente.")

    with advice_box.container(border=True):
        st.markdown("### Explication et conseils generaux")
        st.write("La reponse prudente apparaitra apres analyse.")
