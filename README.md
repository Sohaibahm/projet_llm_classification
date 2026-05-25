# MediAssist AI - Version Streamlit

Cette version est preparee pour etre publiee sur Streamlit Community Cloud.

## Lancer en local

```powershell
cd "C:\Users\Errokh\Documents\new projet 1\streamlit_mediassist"
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Publier sur Streamlit Cloud

1. Creer un repository GitHub.
2. Mettre tout le contenu du dossier `streamlit_mediassist` dans le repository.
3. Aller sur Streamlit Community Cloud.
4. Cliquer sur `New app`.
5. Selectionner le repository.
6. Mettre comme fichier principal :

```text
streamlit_app.py
```

7. Deployer.

## Cle OpenRouter

Le projet fonctionne sans cle OpenRouter grace a un fallback local.

Pour utiliser OpenRouter sur Streamlit Cloud :

```toml
OPENROUTER_API_KEY = "ta_cle_ici"
OPENROUTER_MODEL = "meta-llama/llama-3.1-8b-instruct:free"
```

Ces valeurs doivent etre mises dans `Settings > Secrets`, pas directement dans le code.

## Hugging Face

Par defaut, l'application utilise un fallback local pour la prediction de maladie a partir des symptomes.

Pour activer le vrai modele Hugging Face, ajouter les dependances de `requirements-optional.txt` dans `requirements.txt`, mais attention : `torch` peut etre lourd sur Streamlit Cloud.

## Avertissement medical

Ce projet est educatif. Il ne remplace pas un medecin, ne pose pas de diagnostic definitif et ne prescrit aucun medicament.
