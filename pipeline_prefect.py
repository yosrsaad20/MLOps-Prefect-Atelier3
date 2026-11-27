import argparse
import subprocess  # nosec B404
import sys
from pathlib import Path

from prefect import flow, get_run_logger, task

import main as ml

ROOT = Path(__file__).resolve().parent
FILES = ["main.py", "model_pipeline.py", "pipeline_prefect.py"]
DATA = str(ROOT / "iris.csv")
MODEL = str(ROOT / "models/model.joblib")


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


@task(name="Entrainement du modele")
def train_model(x_train, y_train):
    return ml.train_model(x_train, y_train)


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


@flow(name="train", log_prints=True)
def train_flow():
    x_train, _, y_train, _ = prepare()
    model = train_model(x_train, y_train)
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
    model = train_model(x_train, y_train)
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
