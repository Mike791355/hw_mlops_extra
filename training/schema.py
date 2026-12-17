from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FEAST_REPO = ROOT / "feature_store"
PIPELINE_DIR = ROOT / "dvc_pipeline"
RAW_ORDERS = PIPELINE_DIR / "input" / "orders.parquet"
TRAIN_ORDERS = PIPELINE_DIR / "data" / "train_fraud.parquet"
TEST_ORDERS = PIPELINE_DIR / "data" / "test_fraud.parquet"

ORDER_FEATURES = [
    "total_items_count",
    "total_products_price",
    "total_freight_value",
    "freight_ratio",
    "total_payment_value",
    "max_installments",
    "payment_sequential_count",
    "has_credit_card",
    "has_voucher",
    "has_boleto",
    "order_hour",
    "order_dayofweek",
]
