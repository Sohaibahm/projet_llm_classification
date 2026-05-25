import os
from functools import lru_cache

from app.schemas import DiseasePrediction


@lru_cache(maxsize=1)
def _load_pipeline():
    try:
        from transformers import pipeline

        model_name = os.getenv("HF_SYMPTOM_MODEL", "Zabihin/Symptom_to_Diagnosis")
        return pipeline("text-classification", model=model_name, tokenizer=model_name)
    except Exception:
        return None


class DiseaseModelService:
    def predict(self, symptoms: str) -> DiseasePrediction:
        classifier = _load_pipeline()
        if classifier is not None:
            result = classifier(symptoms, truncation=True)[0]
            return DiseasePrediction(
                predicted_disease=self._clean_label(result.get("label", "unknown")),
                confidence=round(float(result.get("score", 0.0)), 3),
                model=os.getenv("HF_SYMPTOM_MODEL", "Zabihin/Symptom_to_Diagnosis"),
            )

        disease, confidence = self._rule_based_prediction(symptoms)
        return DiseasePrediction(
            predicted_disease=disease,
            confidence=confidence,
            model="fallback-keyword-rules",
        )

    @staticmethod
    def _clean_label(label: str) -> str:
        return label.replace("_", " ").replace("LABEL ", "").strip().lower()

    @staticmethod
    def _rule_based_prediction(symptoms: str) -> tuple[str, float]:
        text = symptoms.lower()
        rules = [
            (("fever", "cough", "fatigue"), "flu", 0.72),
            (("fièvre", "toux", "fatigue"), "grippe", 0.72),
            (("chest pain", "shortness of breath"), "possible cardiac or respiratory issue", 0.68),
            (("douleur thoracique", "essoufflement"), "probleme cardiaque ou respiratoire possible", 0.68),
            (("headache", "nausea", "light"), "migraine", 0.64),
            (("mal de tête", "nausée", "lumière"), "migraine", 0.64),
            (("sore throat", "cough"), "upper respiratory infection", 0.58),
            (("gorge", "toux"), "infection respiratoire haute possible", 0.58),
            (("abdominal pain", "diarrhea"), "gastroenteritis", 0.61),
            (("ventre", "diarrhée"), "gastro-enterite possible", 0.61),
        ]

        for keywords, disease, confidence in rules:
            if all(keyword in text for keyword in keywords):
                return disease, confidence

        return "condition indeterminee", 0.35
