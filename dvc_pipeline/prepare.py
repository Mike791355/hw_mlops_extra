"""Подготовить хронологическое разбиение и срезы признаков для Feast."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from training.schema import FEAST_REPO, ORDER_FEATURES, PIPELINE_DIR, RAW_ORDERS, TEST_ORDERS, TRAIN_ORDERS


PARAMS = PIPELINE_DIR / "params.yaml"
FEATURE_OUTPUT = FEAST_REPO / "data" / "customer_features.parquet"
KEY_COLUMNS = ["order_id", "customer_id", "event_timestamp"]


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def write_olist_orders(data_dir: Path) -> None:
    from common.prepare_fraud_dataset import prepare_fraud_dataset

    with TemporaryDirectory(prefix="olistguard-") as temp_dir:
        train, test = prepare_fraud_dataset(data_dir, Path(temp_dir))

    orders = pd.concat([train, test], ignore_index=True)
    orders = orders.drop(columns="customer_id").rename(
        columns={
            "customer_unique_id": "customer_id",
            "order_purchase_timestamp": "event_timestamp",
        }
    )
    orders["dataset_source"] = "olist_rule_labels"
    write_parquet(orders[KEY_COLUMNS + ORDER_FEATURES + ["is_fraud", "dataset_source"]], RAW_ORDERS)
    print(f"Подготовлено {len(orders)} заказов Olist для DVC. Файл {RAW_ORDERS}")


def write_demo_orders(seed: int) -> None:
    rng = np.random.default_rng(seed)
    size = 2400
    amounts = np.round(rng.lognormal(4.5, 0.75, size), 2)
    freight = np.round(rng.uniform(5, 40, size), 2)
    installments = rng.integers(1, 13, size)
    payment_kind = rng.choice(["card", "voucher", "boleto"], size, p=[0.78, 0.07, 0.15])
    start = pd.Timestamp("2017-09-01", tz="UTC")
    timestamps = start + pd.to_timedelta(rng.integers(0, 180 * 24 * 60, size), unit="min")
    fraud_probability = 0.02 + 0.30 * ((amounts > 170) & (installments >= 7))
    orders = pd.DataFrame(
        {
            "order_id": [f"demo-{index:05d}" for index in range(size)],
            "customer_id": [f"customer-{value:03d}" for value in rng.integers(0, 120, size)],
            "event_timestamp": timestamps,
            "total_items_count": rng.integers(1, 5, size),
            "total_products_price": amounts,
            "total_freight_value": freight,
            "freight_ratio": freight / (amounts + freight),
            "total_payment_value": amounts + freight,
            "max_installments": installments,
            "payment_sequential_count": rng.integers(1, 4, size),
            "has_credit_card": (payment_kind == "card").astype(int),
            "has_voucher": (payment_kind == "voucher").astype(int),
            "has_boleto": (payment_kind == "boleto").astype(int),
            "order_hour": timestamps.hour,
            "order_dayofweek": timestamps.dayofweek,
            "is_fraud": rng.binomial(1, fraud_probability),
            "dataset_source": "synthetic_demo",
        }
    )
    write_parquet(orders, RAW_ORDERS)
    print(f"Демоданные: {len(orders)} заказов, {RAW_ORDERS}")


def customer_snapshots(orders: pd.DataFrame) -> pd.DataFrame:
    # Последний срез доступен для online-демо после всех наблюдаемых заказов.
    watermark = orders["event_timestamp"].max() + pd.Timedelta(microseconds=1)
    snapshots = []
    for customer_id, history in orders.groupby("customer_id", sort=False):
        events = pd.DatetimeIndex(history["event_timestamp"]).as_unit("ns")
        query = events.unique().append(pd.DatetimeIndex([watermark])).as_unit("ns")
        # Все заказы с тем же timestamp исключаются из истории текущего заказа.
        prior_count = events.searchsorted(query, side="left")
        window_start = events.searchsorted(query - pd.Timedelta(days=7), side="left")
        divisor = np.maximum(prior_count, 1)
        payment_total = np.r_[0.0, history["total_payment_value"].cumsum().to_numpy()]
        card_total = np.r_[0.0, history["has_credit_card"].cumsum().to_numpy()]
        max_installments = np.r_[0, history["max_installments"].cummax().to_numpy()]
        snapshots.append(
            pd.DataFrame(
                {
                    "customer_id": customer_id,
                    "event_timestamp": query,
                    "created_timestamp": query,
                    "prior_orders_last_7d": prior_count - window_start,
                    "avg_payment_value": (payment_total[prior_count] / divisor).astype("float32"),
                    "max_installments_hist": max_installments[prior_count].astype("int64"),
                    "credit_card_ratio": (card_total[prior_count] / divisor).astype("float32"),
                }
            )
        )
    return pd.concat(snapshots, ignore_index=True)


def preprocess(cutoff_date: str) -> None:
    orders = pd.read_parquet(RAW_ORDERS)
    required = KEY_COLUMNS + ORDER_FEATURES + ["is_fraud"]
    missing = sorted(set(required) - set(orders))
    if missing:
        raise ValueError(f"В исходном Parquet отсутствуют колонки: {', '.join(missing)}")
    if orders[required].isna().any().any():
        raise ValueError("В обязательных колонках исходного Parquet есть пропущенные значения")
    if orders["order_id"].duplicated().any():
        raise ValueError("В исходном Parquet должна быть одна строка на order_id")
    orders["order_id"] = orders["order_id"].astype(str)
    orders["customer_id"] = orders["customer_id"].astype(str)
    orders["event_timestamp"] = pd.to_datetime(orders["event_timestamp"], utc=True)
    orders[ORDER_FEATURES] = orders[ORDER_FEATURES].apply(pd.to_numeric)
    if not np.isfinite(orders[ORDER_FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Признаки заказа должны быть конечными числами")
    if not orders["is_fraud"].isin([0, 1]).all():
        raise ValueError("is_fraud должен содержать бинарные метки 0 и 1")
    orders["is_fraud"] = orders["is_fraud"].astype("int64")
    if "dataset_source" not in orders:
        orders["dataset_source"] = "provided_parquet"
    orders = orders[required + ["dataset_source"]].sort_values(
        ["event_timestamp", "order_id"], ignore_index=True
    )

    before_cutoff = orders["event_timestamp"] < pd.to_datetime(cutoff_date, utc=True)
    train_orders = orders.loc[before_cutoff]
    test_orders = orders.loc[~before_cutoff]
    if train_orders["is_fraud"].nunique() != 2 or test_orders["is_fraud"].nunique() != 2:
        raise ValueError("Выберите split.test_cutoff_date так, чтобы обе выборки содержали оба класса")

    write_parquet(customer_snapshots(orders), FEATURE_OUTPUT)
    write_parquet(train_orders, TRAIN_ORDERS)
    write_parquet(test_orders, TEST_ORDERS)
    print(f"Данные подготовлены: train={len(train_orders)}, test={len(test_orders)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--from-olist", type=Path, metavar="CSV_DIR", help="Каталог с CSV Olist")
    source.add_argument("--make-demo-input", action="store_true")
    args = parser.parse_args()
    if (args.from_olist is not None or args.make_demo_input) and RAW_ORDERS.exists():
        parser.error(f"Исходный файл уже существует: {RAW_ORDERS}")
    parameters = yaml.safe_load(PARAMS.read_text(encoding="utf-8"))
    if args.from_olist is not None:
        write_olist_orders(args.from_olist)
    elif args.make_demo_input:
        write_demo_orders(parameters["demo"]["random_seed"])
    else:
        preprocess(parameters["split"]["test_cutoff_date"])
