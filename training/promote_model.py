"""Зарегистрировать Custom PyFunc и присвоить новой версии алиас Champion."""

import argparse
import os

import mlflow
from mlflow.tracking import MlflowClient


MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
REGISTERED_MODEL_NAME = "OlistGuard_FraudClassifier"
CHAMPION_ALIAS = "Champion"


def promote_to_champion(run_id: str):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model_uri = run_id if run_id.startswith(("models:/", "runs:/")) else f"runs:/{run_id}/model"
    client = MlflowClient()
    version = mlflow.register_model(model_uri, REGISTERED_MODEL_NAME)
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS, version.version)
    print(f"Версия {version.version}: models:/{REGISTERED_MODEL_NAME}@{CHAMPION_ALIAS}")
    return version


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_uri", help="MODEL_URI или RUN_ID из вывода обучения")
    args = parser.parse_args()
    promote_to_champion(args.model_uri)
