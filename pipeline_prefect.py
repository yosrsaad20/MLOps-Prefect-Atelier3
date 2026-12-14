import argparse
import subprocess  # nosec B404
import sys
from pathlib import Path
import time
import urllib.request
import json

from prefect import flow, get_run_logger, task

import main as ml

ROOT = Path(__file__).resolve().parent
FILES = ["main.py", "model_pipeline.py", "pipeline_prefect.py"]
DATA = str(ROOT / "iris.csv")
MODEL = str(ROOT / "models/model.joblib")
DOCKER_IMAGE = "iris-fastapi:1.0"
DOCKER_HUB_IMAGE = "yosrsaad/iris-fastapi:1.0"
CONTAINER_NAME = "iris-api"
API_URL = "http://localhost:8000/predict"


def run_command(*args):
    # Fixed commands and arguments, no shell or untrusted input.
    result = subprocess.run(  # nosec B603
        [sys.executable, "-m", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    get_run_logger().info(result.stdout + result.stderr)


@task(name="Construction de l'image Docker")
def build_docker_image():
    result = subprocess.run(  # nosec B603, B607
        ["docker", "build", "-t", DOCKER_IMAGE, "."],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    get_run_logger().info(result.stdout + result.stderr)
    return DOCKER_IMAGE


@task(name="Publication sur Docker Hub")
def push_docker_image():
    subprocess.run(  # nosec B603, B607
        ["docker", "tag", DOCKER_IMAGE, DOCKER_HUB_IMAGE],
        cwd=ROOT,
        check=True,
    )

    result = subprocess.run(  # nosec B603, B607
        ["docker", "push", DOCKER_HUB_IMAGE],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    get_run_logger().info(result.stdout + result.stderr)
    return DOCKER_HUB_IMAGE


@task(name="Deploiement du conteneur Docker")
def deploy_docker_container():
    subprocess.run(  # nosec B603, B607
        ["docker", "rm", "-f", CONTAINER_NAME],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    result = subprocess.run(  # nosec B603, B607
        [
            "docker",
            "run",
            "-d",
            "--name",
            CONTAINER_NAME,
            "-p",
            "8000:8000",
            DOCKER_IMAGE,
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    get_run_logger().info("Container ID: %s", result.stdout.strip())
    return result.stdout.strip()


@task(name="Test de l'API Docker")
def test_docker_api():
    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }

    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        API_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    for attempt in range(10):
        try:
            with urllib.request.urlopen(request, timeout=5) as response:  # nosec B310
                result = json.loads(response.read().decode("utf-8"))

            get_run_logger().info("API test successful: %s", result)
            return result

        except Exception:
            if attempt == 9:
                raise
            time.sleep(2)


@task(name="Recuperation du projet Git")
def retrieve_project():
    result = subprocess.run(  # nosec B603, B607
        ["bash", "sync_repo.sh"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    get_run_logger().info(result.stdout + result.stderr)


@task(name="Verification des dependances")
def verify_dependencies():
    from importlib.metadata import version

    for package in (
        "pandas",
        "scikit-learn",
        "joblib",
        "mlflow",
        "prefect",
        "black",
        "flake8",
        "bandit",
        "pytest",
    ):
        get_run_logger().info("%s: %s (already installed)", package, version(package))


@task(name="Formatage du code")
def format_code():
    run_command("black", *FILES)


@task(name="Qualite du code")
def quality_code():
    run_command("flake8", "--max-line-length=88", *FILES)


@task(name="Securite du code")
def security_code():
    run_command("bandit", *FILES)


@task(name="Tests unitaires")
def unit_tests():
    run_command("pytest", "-v", "test_model.py")


@task(name="Preparation des donnees")
def prepare():
    return ml.prepare_data(DATA, "target")


@task(name="Entrainement et suivi MLflow")
def train_model(x_train, y_train, x_test, y_test):
    model, metrics = ml.train_and_log(
        x_train,
        y_train,
        x_test,
        y_test,
    )
    get_run_logger().info(
        "MLflow run completed. Accuracy: %.4f",
        metrics["accuracy"],
    )
    return model


@task(name="Sauvegarde du modele")
def save(model):
    return ml.save_model(model, MODEL)


@task(name="Chargement du modele")
def load():
    return ml.load_model(MODEL)


@task(name="Evaluation du modele")
def evaluate(model, x_test, y_test):
    metrics = ml.evaluate_model(model, x_test, y_test)
    get_run_logger().info("Accuracy: %.4f\n%s", metrics["accuracy"], metrics["report"])
    return metrics


@task(name="Prediction")
def prediction(model, features):
    result = ml.predict(model, features)
    get_run_logger().info("Prediction: %s", result)
    return result


@flow(name="code", log_prints=True)
def code_flow():
    verify_dependencies()
    format_code()
    quality_code()
    security_code()
    unit_tests()


@flow(name="docker-deployment", log_prints=True)
def docker_flow():
    build_docker_image()
    push_docker_image()
    deploy_docker_container()
    return test_docker_api()


@flow(name="train", log_prints=True)
def train_flow():
    x_train, x_test, y_train, y_test = prepare()
    model = train_model(x_train, y_train, x_test, y_test)
    return save(model)


@flow(name="evaluate", log_prints=True)
def evaluate_flow():
    model = load()
    _, x_test, _, y_test = prepare()
    metrics = evaluate(model, x_test, y_test)
    prediction(model, x_test.iloc[:1])
    return metrics


@flow(name="all", log_prints=True)
def all_flow(sync_git: bool = False):
    if sync_git:
        retrieve_project()
    code_flow()
    x_train, x_test, y_train, y_test = prepare()
    model = train_model(x_train, y_train, x_test, y_test)
    save(model)
    metrics = evaluate(model, x_test, y_test)
    prediction(model, x_test.iloc[:1])
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    flows = {
        "all": all_flow,
        "train": train_flow,
        "entrainement": train_flow,
        "evaluate": evaluate_flow,
        "code": code_flow,
    }
    parser.add_argument("--flow", choices=flows, default="all")
    parser.add_argument("--sync-git", action="store_true")
    args = parser.parse_args()
    if args.flow == "all":
        all_flow(sync_git=args.sync_git)
    else:
        flows[args.flow]()
