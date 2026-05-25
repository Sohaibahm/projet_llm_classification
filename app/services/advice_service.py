import os

import requests

from app.schemas import AdviceRequest, AdviceResponse


SYSTEM_PROMPT = (
    "Tu es un assistant d'orientation medicale educatif. "
    "Tu ne poses pas de diagnostic definitif. "
    "Tu ne prescris pas de medicaments. "
    "Tu donnes des conseils generaux prudents et tu recommandes de consulter un professionnel."
)


class AdviceService:
    def generate(self, request: AdviceRequest) -> AdviceResponse:
        api_key = os.getenv("OPENROUTER_API_KEY")
        if api_key:
            try:
                return AdviceResponse(
                    message=self._call_openrouter(api_key, request),
                    provider="openrouter",
                )
            except Exception:
                pass

        return AdviceResponse(
            message=self._fallback_advice(request),
            provider="fallback-template",
        )

    def _call_openrouter(self, api_key: str, request: AdviceRequest) -> str:
        model = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct:free")
        prompt = (
            "A partir des informations suivantes :\n"
            f"- Risque maladie : {request.risk_prediction}\n"
            f"- Probabilite : {request.risk_probability:.2f}\n"
            f"- Maladie probable : {request.predicted_disease}\n"
            f"- Symptomes : {request.symptoms}\n\n"
            "Genere une reponse courte, claire et prudente avec : "
            "resume, explication possible, conseils generaux non medicamenteux, "
            "quand consulter rapidement, disclaimer medical."
        )
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.2,
                "max_tokens": 450,
            },
            timeout=30,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()

    @staticmethod
    def _fallback_advice(request: AdviceRequest) -> str:
        vigilance = "modere" if request.risk_probability < 0.7 else "eleve"
        return (
            f"Les informations fournies indiquent un risque {request.risk_prediction} "
            f"avec une probabilite estimee a {request.risk_probability:.2f}. "
            f"Les symptomes peuvent etre compatibles avec : {request.predicted_disease}. "
            f"Le niveau de vigilance est {vigilance}. Reposez-vous, hydratez-vous, "
            "surveillez l'evolution des symptomes et evitez l'automedication. "
            "Consultez rapidement en cas de difficulte respiratoire, douleur thoracique, "
            "malaise important, confusion, fievre persistante ou aggravation. "
            "Ce message est informatif et ne remplace pas l'avis d'un medecin."
        )
