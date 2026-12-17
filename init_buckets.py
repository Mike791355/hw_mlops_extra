"""Подготовить S3-бакеты для MLflow и DVC перед запуском сервера."""

import os

import boto3


if __name__ == "__main__":
    s3 = boto3.client("s3", endpoint_url=os.environ["MLFLOW_S3_ENDPOINT_URL"])
    existing = {bucket["Name"] for bucket in s3.list_buckets()["Buckets"]}
    for name in ("mlflow-artifacts", "dvc-storage"):
        if name not in existing:
            s3.create_bucket(Bucket=name)
