Atelier 4 - FastAPI uniquement

Extraire app.py et exemple_prediction.json dans le projet MLOps_Prefect existant.
Activer l'environnement virtuel existant : source .venv/bin/activate
Verifier le modele : ls models/model.joblib
Si absent : python main.py
Ajouter fastapi et uvicorn a requirements.txt si absents.
Lancer : python -m uvicorn app:app --reload --host 0.0.0.0 --port 8000
Ouvrir http://127.0.0.1:8000/docs
POST /predict > Try it out > coller le contenu de exemple_prediction.json > Execute.
Resultat attendu : HTTP 200, {"prediction": 0}.
Arreter le serveur : Ctrl+C.
Aucune installation automatique, aucun changement Prefect.
L'etape 4 du sujet (integration Prefect) est volontairement exclue.
