# Atelier 3 — Prefect (WSL Ubuntu 24.04)

## Existing environment (no installation)
Activate the same virtual environment where you already installed the eight dependencies.
From the extracted directory:

    bash setup.sh

This only verifies packages, formats the code and configures Prefect. No downloads or new virtual environment. In every new terminal activate your own existing environment (for example `source .venv/bin/activate` if that is where you installed the packages). Use `python3` instead of `python` if needed.

## Terminal 1 — server

    prefect server start

Open http://localhost:4200 on Windows. Keep the terminal running.

## Terminal 2 — deployment runner
Open a new PowerShell, enter WSL and cd to this extracted project directory.

    prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api
    python deploiement_prefect.py

Keep it running. Four deployments are registered; all runs daily at 02:00 Africa/Tunis.

## Terminal 3 — triggers
Open another WSL terminal in the same project directory.

    prefect deployment ls
    prefect deployment run 'all/ml-pipeline-all'

In the UI select Flow Runs, open the run and inspect tasks and logs. Wait until all completes before triggering evaluate.

    prefect deployment run 'train/ml-pipeline-train'
    prefect deployment run 'evaluate/ml-pipeline-evaluate'
    prefect deployment run 'code/ml-pipeline-code'

Alternatively, execute flows directly while server is running:

    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow entrainement
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code

Expected model: models/model.joblib; expected accuracy approximately 93.33% (may vary by library version); prediction in logs. Code checks scan only the three specified Python files. Git is optional until a remote exists.

## Step 6 — remote Git (create an empty repository on GitHub first)

    git init -b main
    git add .
    git commit -m "Atelier 3 Prefect"
    git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPO.git
    git push -u origin main
    python pipeline_prefect.py --flow all --sync-git

Replace the URL with your actual repository. Git may require your identity and authentication. The optional Git retrieval task runs before dependency verification, using fast-forward-only pull. To enable it in the deployment, set the deployment parameter sync_git to true when launching from the UI. Restart the deployment runner after changing Python code so the updated code is loaded.

## Verification
Local ML script and pytest passed in the creation environment. Prefect, Black, Flake8 and Bandit were not installed there, so full orchestration and code checks must be verified in your WSL environment. The deployment uses Prefect 3.x; this version of setup installs nothing.
