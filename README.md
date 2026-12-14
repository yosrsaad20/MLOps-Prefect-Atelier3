# Atelier 6 — End-to-End MLOps Pipeline

**Technologies:** Python · Scikit-learn · Prefect · FastAPI · Streamlit · MLflow · Docker · Docker Compose

## 1. Project Overview

This project implements an end-to-end Machine Learning Operations (MLOps) pipeline using the Iris dataset.

It covers the complete ML lifecycle, from data preparation and model training to evaluation, API deployment, experiment tracking, and automated orchestration.

The project also provides a web interface for interacting with the prediction API and a dedicated MLflow tracking server for recording experiments, metrics, and model artifacts.

### Main objectives

- Automate machine learning workflows with Prefect.
- Train, evaluate, and save a Scikit-learn classification model.
- Build and deploy a prediction API using FastAPI.
- Provide a user-friendly prediction interface using Streamlit.
- Containerize the applications with Docker.
- Orchestrate the services using Docker Compose.
- Track experiments, metrics, and model artifacts using MLflow.
- Publish Docker images to Docker Hub.

## 2. Project Architecture

The application consists of three main services:

| Service | Technology | Port |
|---|---|---|
| Prediction API | FastAPI | 8000 |
| Web interface | Streamlit | 8501 |
| Experiment tracking | MLflow | 5000 |
| Workflow orchestration | Prefect | 4200 |

### Architecture overview

```text
                 IRIS DATASET
                      |
                      v
              PREFECT PIPELINE
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
       Prepare      Train      Evaluate
        Data        Model       Model
          |           |           |
          +-----------+-----------+
                      |
                      v
               MODEL STORAGE
               model.joblib
                      |
          +-----------+-----------+
          |                       |
          v                       v
      FASTAPI API              MLFLOW
       Port 8000               Port 5000
          |
          v
      STREAMLIT
      Port 8501

          DOCKER COMPOSE
       Orchestrates all services
```

## 3. Technologies Used

- **Python 3.12:** Main programming language.
- **Pandas:** Data manipulation.
- **Scikit-learn:** Machine learning model training and evaluation.
- **Joblib:** Model serialization.
- **Prefect 3:** Workflow orchestration and automation.
- **FastAPI:** REST API for model predictions.
- **Streamlit:** Interactive prediction interface.
- **MLflow 3.18.1:** Experiment tracking and model artifact storage.
- **Docker:** Application containerization.
- **Docker Compose:** Multi-container orchestration.
- **Black, Flake8 and Bandit:** Code formatting, quality and security checks.
- **Pytest:** Unit testing.

## 4. Project Structure

```text
MLOps_Prefect/
│
├── models/
│   └── model.joblib
│
├── mlruns/
│
├── main.py
├── model_pipeline.py
├── pipeline_prefect.py
├── deploiement_prefect.py
│
├── app.py
├── streamlit_app.py
│
├── Dockerfile
├── Dockerfile.ui
├── Dockerfile.mlflow
├── docker-compose.yml
│
├── requirements.txt
├── requirements-docker.txt
├── requirements-ui.txt
├── requirements-mlflow.txt
│
├── iris.csv
├── test_model.py
├── mlflow_log_model.py
├── mlflow.db
│
├── .dockerignore
├── setup.sh
├── sync_repo.sh
└── README.md
```

## 5. Environment Setup

### Requirements

- Python 3.12
- Docker Engine
- Docker Compose
- WSL2 with Ubuntu 24.04 (for the development environment)

### Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install Python dependencies

```bash
pip install -r requirements.txt
```

The additional application dependencies are defined separately:

```bash
pip install -r requirements-docker.txt
pip install -r requirements-ui.txt
pip install -r requirements-mlflow.txt
```

### Run the setup script

```bash
bash setup.sh
```

The setup script verifies the installed packages, formats the Python code with Black, and configures the Prefect API URL.

**Note:** The setup script does not install packages. Dependencies must be installed beforehand.

## 6. Machine Learning Pipeline

The ML pipeline uses the Iris dataset to train a classification model.

### Main operations

1. Data preparation and splitting.
2. Model training.
3. Model serialization using Joblib.
4. Model loading.
5. Evaluation using classification metrics.
6. Prediction using the trained model.

### Execute the complete pipeline

```bash
python pipeline_prefect.py --flow all
```

### Execute individual operations

Training:

```bash
python pipeline_prefect.py --flow train
```

Evaluation:

```bash
python pipeline_prefect.py --flow evaluate
```

Code verification:

```bash
python pipeline_prefect.py --flow code
```

### Expected results

The trained model is saved at:

```text
models/model.joblib
```

The evaluation performed during the project achieved approximately:

**Accuracy: 93.33%**

The exact result may vary depending on the model and library versions.

## 7. FastAPI Prediction Service

FastAPI exposes the trained machine learning model through a REST API.

### Build the Docker image

```bash
docker build -t iris-fastapi:1.0 .
```

### Run the container

```bash
docker run -d \
  --name iris-api \
  -p 8000:8000 \
  iris-fastapi:1.0
```

### Access the API

Swagger documentation:

http://localhost:8000/docs

Prediction endpoint:

```text
POST /predict
```

### Example request

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

### Expected response

```json
{
  "prediction": 0
}
```

The prediction classes are:

- 0: Iris Setosa
- 1: Iris Versicolor
- 2: Iris Virginica

## 8. Streamlit Web Interface

A graphical interface was developed to allow users to test the prediction API without manually sending HTTP requests.

The interface allows users to:

- Enter the four Iris flower measurements.
- Submit the measurements to FastAPI.
- Receive the predicted flower species.
- View the prediction result.

### Build the Streamlit image

```bash
docker build -f Dockerfile.ui -t iris-streamlit:1.0 .
```

The Streamlit service is configured to communicate with the FastAPI service using the Docker Compose service hostname:

```text
http://api:8000/predict
```

Web interface:

http://localhost:8501

The interface was tested successfully and returned **Iris Setosa** for the default measurements.

## 9. Docker Images and Docker Hub

Three Docker images were created for the project.

| Image | Purpose |
|---|---|
| `yosrsaad/iris-fastapi:1.0` | Prediction API |
| `yosrsaad/iris-streamlit:1.0` | Web interface |
| `yosrsaad/iris-mlflow:1.0` | MLflow tracking server |

### Build the images

```bash
docker build -t iris-fastapi:1.0 .
docker build -f Dockerfile.ui -t iris-streamlit:1.0 .
docker build -f Dockerfile.mlflow -t iris-mlflow:1.0 .
```

### Authenticate with Docker Hub

```bash
docker login
```

### Tag the images

```bash
docker tag iris-fastapi:1.0 yosrsaad/iris-fastapi:1.0
docker tag iris-streamlit:1.0 yosrsaad/iris-streamlit:1.0
docker tag iris-mlflow:1.0 yosrsaad/iris-mlflow:1.0
```

### Publish the images

```bash
docker push yosrsaad/iris-fastapi:1.0
docker push yosrsaad/iris-streamlit:1.0
docker push yosrsaad/iris-mlflow:1.0
```

### Docker Hub repositories

- FastAPI: https://hub.docker.com/r/yosrsaad/iris-fastapi
- Streamlit: https://hub.docker.com/r/yosrsaad/iris-streamlit
- MLflow: https://hub.docker.com/r/yosrsaad/iris-mlflow

## 10. MLflow Experiment Tracking

A dedicated MLflow Docker image was created to run the experiment tracking server.

MLflow is used to:

- Record experiment runs.
- Store model parameters.
- Track evaluation metrics.
- Save trained model artifacts.
- Inspect experiment history through a web interface.

### Build the MLflow image

```bash
docker build -f Dockerfile.mlflow -t iris-mlflow:1.0 .
```

### MLflow configuration

The MLflow server uses:

- Backend store: SQLite database (`mlflow.db`).
- Artifact storage: `mlruns/`.
- Server port: `5000`.
- MLflow version: `3.18.1`.

### Access MLflow

http://localhost:5000

### Connect Python to the MLflow server

```python
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")

mlflow.set_experiment("Iris Docker Atelier")

with mlflow.start_run(run_name="Docker_MLflow_Test"):
    mlflow.log_param("model", "RandomForest")
    mlflow.log_metric("accuracy", 0.95)
```

### Log the trained model

```python
import mlflow
import joblib

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("Iris Docker Atelier")

model = joblib.load("models/model.joblib")

with mlflow.start_run(run_name="Docker_Iris_Model_Storage"):
    mlflow.log_metric("accuracy", 0.9333)
    mlflow.sklearn.log_model(model, "iris-model")
```

The model artifact can be inspected in the MLflow UI under the corresponding run's **Artifacts** section.

The database and artifact directory are mounted into the MLflow container to preserve access to the existing experiment data.

**Important:** The current Docker Compose configuration uses the absolute WSL project path `/mnt/c/Users/Lenovo/Desktop/MLOps_Prefect`. If the project is moved, update the bind mount and corresponding MLflow database and artifact paths.

## 11. Docker Compose Orchestration

Docker Compose is used to start and manage all three application services together.

### Start the services

```bash
docker compose up -d
```

### Check running containers

```bash
docker compose ps
```

Expected services:

| Container | Port |
|---|---|
| iris-api | 8000 |
| iris-streamlit | 8501 |
| iris-mlflow | 5000 |

### Access the services

- FastAPI: http://localhost:8000/docs
- Streamlit: http://localhost:8501
- MLflow: http://localhost:5000

### View logs

```bash
docker compose logs
```

For an individual service:

```bash
docker compose logs api
docker compose logs web
docker compose logs mlflow
```

### Stop the services

```bash
docker compose down
```

The Compose file currently references locally built image names. Build the three images before launching Compose, or pull the corresponding Docker Hub images and update the Compose configuration.

**Important:** Do not run the Prefect Docker deployment while the Compose-managed API is running. The Prefect Docker flow removes and recreates the `iris-api` container independently, which conflicts with the Compose-managed service.

## 12. Prefect Workflow Orchestration

Prefect automates the execution of the machine learning pipeline and Docker deployment tasks.

### Implemented flows

| Flow | Tasks |
|---|---|
| `all` | Code checks, data preparation, training, saving, evaluation and prediction |
| `train` | Data preparation, training and model saving |
| `evaluate` | Model loading, evaluation and prediction |
| `code` | Dependency verification, Black, Flake8, Bandit and Pytest |
| `docker-deployment` | Docker image build, Docker Hub push, container deployment and API test |

### Start the Prefect server

In Terminal 1:

```bash
prefect server start
```

Open:

http://localhost:4200

### Configure Prefect

In Terminal 2:

```bash
source .venv/bin/activate
prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api
```

### Register and serve the deployments

```bash
python deploiement_prefect.py
```

Keep this terminal running.

Five deployments are registered:

| Deployment | Purpose | Schedule |
|---|---|---|
| `ml-pipeline-all` | Complete ML pipeline | Daily at 02:00 Africa/Tunis |
| `ml-pipeline-train` | Training | Manual |
| `ml-pipeline-evaluate` | Evaluation | Manual |
| `ml-pipeline-code` | Code quality and tests | Manual |
| `docker-deployment` | Docker automation | Manual |

### List deployments

In another terminal:

```bash
prefect deployment ls
```

### Trigger deployments

Complete ML pipeline:

```bash
prefect deployment run 'all/ml-pipeline-all'
```

Training:

```bash
prefect deployment run 'train/ml-pipeline-train'
```

Evaluation:

```bash
prefect deployment run 'evaluate/ml-pipeline-evaluate'
```

Code verification:

```bash
prefect deployment run 'code/ml-pipeline-code'
```

Docker deployment:

```bash
prefect deployment run 'docker-deployment/docker-deployment'
```

The Docker deployment builds and publishes the FastAPI image, deploys the API container, and tests its prediction endpoint.

**Note:** Run the Docker deployment separately from the Docker Compose application to avoid the container-name conflict described above.

### Inspect workflow execution

Open the Prefect UI:

http://localhost:4200

Navigate to **Flow Runs** to inspect:

- Workflow execution status.
- Individual task status.
- Logs.
- Errors and execution history.

## 13. Testing and Verification

The following operations were successfully tested during project development:

| Test | Result |
|---|---|
| FastAPI Docker image build | Passed |
| FastAPI prediction endpoint | Passed |
| Docker Hub FastAPI publication | Passed |
| Streamlit Docker image build | Passed |
| Streamlit prediction interface | Passed |
| MLflow Docker image build | Passed |
| MLflow server startup | Passed |
| MLflow metrics logging | Passed |
| MLflow model artifact storage | Passed |
| Docker Compose startup | Passed |
| Prefect complete pipeline | Passed |
| Prefect training flow | Passed |
| Prefect evaluation flow | Passed |
| Prefect code quality flow | Passed |
| Pytest | 1 test passed |
| Bandit | 0 issues identified |

### Model evaluation

The evaluation flow achieved approximately:

```text
Accuracy: 0.9333
```

### Example prediction

```text
Input:
[5.1, 3.5, 1.4, 0.2]

Prediction:
Iris Setosa
```

## 14. Useful Commands

Check Docker images:

```bash
docker images
```

Check running containers:

```bash
docker ps
```

Check Compose services:

```bash
docker compose ps
```

View application logs:

```bash
docker compose logs -f
```

Stop the Compose application:

```bash
docker compose down
```

Run unit tests:

```bash
python -m pytest -v
```

Run code formatting:

```bash
python -m black main.py model_pipeline.py pipeline_prefect.py
```

Run code quality checks:

```bash
python -m flake8 --max-line-length=88 main.py model_pipeline.py pipeline_prefect.py
```

Run security checks:

```bash
python -m bandit main.py model_pipeline.py pipeline_prefect.py
```

## 15. Conclusion

This project demonstrates an end-to-end MLOps workflow by combining machine learning, workflow orchestration, API deployment, containerization, experiment tracking, and web-based interaction.

The integration of Prefect, Docker, FastAPI, Streamlit, and MLflow provides a modular and reproducible environment for developing, deploying, monitoring, and managing machine learning applications.
