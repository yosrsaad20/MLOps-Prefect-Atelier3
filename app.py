from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

from model_pipeline import load_model, predict

app = FastAPI(title="Iris Prediction API", version="1.0")
MODEL_PATH = Path(__file__).resolve().parent / "models" / "model.joblib"

if not MODEL_PATH.is_file():
    raise RuntimeError("Modele absent. Executez python main.py avant de lancer l'API.")

model = load_model(MODEL_PATH)
print("Model loaded successfully")


class IrisFeatures(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@app.post("/predict")
def predict_iris(features: IrisFeatures):
    try:
        data = pd.DataFrame(
            [[features.sepal_length, features.sepal_width,
              features.petal_length, features.petal_width]],
            columns=["sepal length (cm)", "sepal width (cm)",
                     "petal length (cm)", "petal width (cm)"],
        )
        return {"prediction": int(predict(model, data)[0])}
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Erreur de prediction") from exc
