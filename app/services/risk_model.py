from pathlib import Path

import joblib
import numpy as np

from app.schemas import PatientData, RiskPrediction


MODEL_PATH = Path("models/risk_model.joblib")


class RiskModelService:
    def __init__(self) -> None:
        self.pipeline = None
        if MODEL_PATH.exists():
            self.pipeline = joblib.load(MODEL_PATH)

    def predict(self, patient: PatientData) -> RiskPrediction:
        features = np.array([[
            patient.age,
            patient.sex,
            patient.chest_pain_type,
            patient.resting_bp,
            patient.cholesterol,
            patient.fasting_blood_sugar,
            patient.rest_ecg,
            patient.max_heart_rate,
        ]])

        if self.pipeline is not None:
            probability = float(self.pipeline.predict_proba(features)[0][1])
            return RiskPrediction(
                prediction="malade" if probability >= 0.5 else "non malade",
                probability=round(probability, 3),
                model="local-mlp-risk-model",
            )

        probability = self._heuristic_probability(patient)
        return RiskPrediction(
            prediction="malade" if probability >= 0.5 else "non malade",
            probability=round(probability, 3),
            model="fallback-heuristic",
        )

    @staticmethod
    def _heuristic_probability(patient: PatientData) -> float:
        score = 0.0
        score += max(patient.age - 45, 0) / 45
        score += max(patient.resting_bp - 120, 0) / 80
        score += max(patient.cholesterol - 190, 0) / 180
        score += max(150 - patient.max_heart_rate, 0) / 90
        score += 0.22 if patient.chest_pain_type in (2, 3) else 0.0
        score += 0.12 if patient.fasting_blood_sugar else 0.0
        score += 0.08 if patient.rest_ecg else 0.0
        return min(max(score / 2.4, 0.05), 0.95)
