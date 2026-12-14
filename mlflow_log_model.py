from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature

MODEL_PATH = Path("models/model.joblib")

if not MODEL_PATH.exists():
    raise FileNotFoundError("Trained model not found!")

# Load the existing trained model
model = joblib.load(MODEL_PATH)

# Example input
input_example = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=[
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)",
    ],
)

# Generate prediction and model signature
prediction = model.predict(input_example)
signature = infer_signature(input_example, prediction)

# Configure MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Iris Docker Atelier")

with mlflow.start_run(run_name="existing-iris-model") as run:

    mlflow.log_param("model_type", "Logistic Regression")
    mlflow.log_param("dataset", "Iris")

    # Save original model file as an artifact
    mlflow.log_artifact(
        str(MODEL_PATH),
        artifact_path="original_model",
    )

    # Log model in MLflow format
    mlflow.sklearn.log_model(
        sk_model=model,
        name="iris-model",
        signature=signature,
        input_example=input_example,
    )

    run_id = run.info.run_id

print("MLflow logging completed!")
print("Run ID:", run_id)
print("Model URI:", f"runs:/{run_id}/iris-model")
