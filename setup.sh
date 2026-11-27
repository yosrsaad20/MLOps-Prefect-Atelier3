#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=$(command -v python || command -v python3)
"$PYTHON" -c 'from importlib.metadata import version; [print(p, version(p)) for p in ("pandas", "scikit-learn", "joblib", "prefect", "black", "flake8", "bandit", "pytest")]'
"$PYTHON" -m black main.py model_pipeline.py pipeline_prefect.py
"$PYTHON" -m prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api
printf '\nSetup complete. No packages installed. Use the same Python environment in every terminal.\n'
