# HW07 — DVC, Feast и MLflow

В этой работе я обучаю CatBoost для оценки риска заказа. DVC хранит версии данных, Feast добавляет историю покупателя, а Optuna подбирает параметры и записывает результаты в MLflow. Готовая модель доступна по алиасу `Champion`.

## 1. Запуск сервисов

Нужны Python 3.11, uv и Docker Compose. Все команды запускаются из папки проекта.

```bash
uv sync --locked --python 3.11
export MLFLOW_PORT=5050
export MLFLOW_TRACKING_URI="http://localhost:$MLFLOW_PORT"
export MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false
docker compose up -d --build --wait
```

[MLflow](http://localhost:5050) работает на порту 5050, потому что на macOS порт 5000 может быть занят. Postgres хранит данные MLflow, RustFS хранит артефакты и данные DVC, Redis хранит признаки. Для этого запуска ClickHouse не нужен.

## 2. Данные и DVC

Исходные шесть CSV Olist лежат в `../archive2`. Если они в другой папке, укажи её в команде. Скрипт из `common` создаёт метки `is_fraud` по правилам риска. Заказы Olist реальные, метки учебные.

```bash
uv run python -m dvc_pipeline.prepare --from-olist ../archive2
export DVC_SITE_CACHE_DIR="$PWD/.dvc-site-cache"
uv run dvc add dvc_pipeline/input/orders.parquet
uv run dvc repro dvc_pipeline/dvc.yaml:preprocess
uv run dvc status dvc_pipeline/dvc.yaml
```

Первая команда нужна, если входного `dvc_pipeline/input/orders.parquet` ещё нет. Вместо CSV можно создать учебный набор командой `uv run python -m dvc_pipeline.prepare --make-demo-input`. Можно и подложить свой Parquet с одной строкой на заказ. Нужны `order_id`, стабильный `customer_id`, `event_timestamp`, `is_fraud` и признаки из `ORDER_FEATURES` в [training/schema.py](training/schema.py).

DVC уже настроен в `.dvc/config`. Дата разделения указана в `dvc_pipeline/params.yaml`. После `dvc repro` получаются train, holdout и Parquet с признаками для Feast. В Git хранятся файлы `orders.parquet.dvc` и `dvc.lock`. Чтобы сохранить сами данные в локальном RustFS, запусти:

```bash
AWS_ACCESS_KEY_ID=olistguard_admin AWS_SECRET_ACCESS_KEY=olistguard_password uv run dvc push
```

## 3. Признаки в Feast

```bash
(cd feature_store && uv run feast apply)
uv run python -m feature_store.materialize
```

Для обучения Feast берёт признаки из Parquet, а для онлайн-скоринга последние значения загружаются в Redis. История заказа включает только предыдущие заказы покупателя. Заказы с одинаковым временем получают одинаковую историю и остаются в выборке.

## 4. Обучение и скоринг

```bash
uv run python -m training.train_optuna --trials 5
```

В MLflow видны общий запуск и пять дочерних запусков. В каждом trial записываются параметры и средний `val_pr_auc` по фолдам. Модель с лучшими параметрами обучается на всём train и проверяется на отдельном holdout.

Подставь `MODEL_URI` из вывода обучения:

```bash
uv run python -m training.promote_model 'models:/m-...'
uv run python -m training.score_online --example
```

Команда скоринга читает признаки из Redis и возвращает пять вероятностей через `OlistGuard_FraudClassifier@Champion`. Для своего файла используй `--input orders.parquet` с `customer_id` и признаками заказа.

## Результат

На Olist получилось 44 890 заказов в train и 53 775 в holdout. В Redis загружены признаки для 95 419 покупателей. Лучшая PR-AUC на кросс-валидации составила 0,4223. На holdout PR-AUC составила 0,4083, ROC-AUC — 0,8945. В проверенном прогоне алиас `Champion` указывал на версию 2.

```bash
uv run pytest tests/ -q
```

Проверки покрывают DVC-конфигурацию, исторические признаки, дочерние запуски MLflow и загрузку модели по алиасу.
