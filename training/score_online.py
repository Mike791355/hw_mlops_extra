"""Скоринг заказов через Redis и модель Champion."""

import argparse
import os
from pathlib import Path

import mlflow
import pandas as pd
from feast import FeatureStore

from feature_store.features import CUSTOMER_FEATURE_REFS, CUSTOMER_FEATURES, CUSTOMER_FEATURES_PATH
from training.promote_model import CHAMPION_ALIAS, MLFLOW_TRACKING_URI, REGISTERED_MODEL_NAME
from training.schema import FEAST_REPO, ORDER_FEATURES, TEST_ORDERS


def score_orders(orders: pd.DataFrame) -> pd.DataFrame:
    requests = orders[["customer_id", *ORDER_FEATURES]].reset_index(drop=True)
    if requests.empty or requests["customer_id"].isna().any():
        raise ValueError("Передайте хотя бы один заказ с заполненным customer_id")
    requests["customer_id"] = requests["customer_id"].astype(str)

    store = FeatureStore(repo_path=str(FEAST_REPO))
    response = store.get_online_features(
        features=CUSTOMER_FEATURE_REFS,
        entity_rows=requests[["customer_id"]].to_dict("records"),
    )
    customer_features = response.to_df()[CUSTOMER_FEATURES]
    missing = customer_features.isna().any(axis=1)
    if missing.any():
        customers = ", ".join(requests.loc[missing, "customer_id"].unique())
        raise ValueError(f"В Redis отсутствуют признаки для customer_id: {customers}")

    model_input = pd.concat([requests[ORDER_FEATURES], customer_features], axis=1)
    model_input = model_input.astype("float64")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    # Через MLflow API доступны артефакты из внутренней сети Compose.
    os.environ.setdefault("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "false")
    champion = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL_NAME}@{CHAMPION_ALIAS}")
    result = requests[["customer_id"]].copy()
    if "order_id" in orders:
        result.insert(0, "order_id", orders["order_id"].to_numpy())
    result["fraud_probability"] = champion.predict(model_input)
    return result


def example_orders() -> pd.DataFrame:
    orders = pd.read_parquet(TEST_ORDERS, columns=["customer_id", *ORDER_FEATURES]).head(5).copy()
    latest = pd.read_parquet(CUSTOMER_FEATURES_PATH, columns=["event_timestamp"])[
        "event_timestamp"
    ].max()
    order_time = latest + pd.Timedelta(microseconds=1)
    orders.insert(0, "order_id", [f"online-example-{index}" for index in range(len(orders))])
    orders["order_hour"] = order_time.hour
    orders["order_dayofweek"] = order_time.dayofweek
    return orders


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--example", action="store_true", help="Пять демонстрационных новых заказов")
    source.add_argument("--input", type=Path, help="Parquet заказов для скоринга")
    args = parser.parse_args()
    orders = example_orders() if args.example else pd.read_parquet(args.input)
    print(score_orders(orders).to_string(index=False))
