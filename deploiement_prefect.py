from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import all_flow, cd_flow, code_flow, evaluate_flow, train_flow

if __name__ == "__main__":
    serve(
        all_flow.to_deployment(
            name="ml-pipeline-all",
            schedule=Cron("30 14 * * *", timezone="Africa/Tunis"),
            tags=["full-pipeline", "mlops"],
        ),
        train_flow.to_deployment(name="ml-pipeline-train", tags=["mlops"]),
        evaluate_flow.to_deployment(name="ml-pipeline-evaluate", tags=["mlops"]),
        code_flow.to_deployment(name="ml-pipeline-code", tags=["mlops"]),
        cd_flow.to_deployment(name="ml-pipeline-cd", tags=["mlops", "docker"]),
    )
