"""Загрузить срезы за фактический интервал входных данных в Redis."""

import pandas as pd
from feast import FeatureStore

from feature_store.features import CUSTOMER_FEATURES_PATH
from training.schema import FEAST_REPO


if __name__ == "__main__":
    timestamps = pd.read_parquet(CUSTOMER_FEATURES_PATH, columns=["event_timestamp"])[
        "event_timestamp"
    ]
    # Правая граница включает последний срез и при полуоткрытом интервале.
    start = timestamps.min().to_pydatetime()
    end = (timestamps.max() + pd.Timedelta(microseconds=1)).to_pydatetime()
    FeatureStore(repo_path=str(FEAST_REPO)).materialize(start, end)
