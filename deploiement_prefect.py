from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    all_flow,
    code_flow,
    evaluate_flow,
    train_flow,
    docker_flow,
)

if __name__ == "__main__":
    serve(
        all_flow.to_deployment(name="ml-pipeline-all", schedules=[Cron("0 2 * * *", timezone="Africa/Tunis")]),
        train_flow.to_deployment(name="ml-pipeline-train"),
        evaluate_flow.to_deployment(name="ml-pipeline-evaluate"),
        code_flow.to_deployment(name="ml-pipeline-code"),
	docker_flow.to_deployment(name="docker-deployment"),
    
)
