"""Обучение CatBoost с Optuna и MLflow."""

import argparse
import os
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from feast import FeatureStore
from mlflow.models import infer_signature
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from feature_store.features import CUSTOMER_FEATURE_REFS, CUSTOMER_FEATURES
from training.pyfunc_model import FraudPyFuncModel
from training.schema import FEAST_REPO, ORDER_FEATURES, TEST_ORDERS, TRAIN_ORDERS


MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = "olistguard_fraud_hpo"
FEATURE_COLS = ORDER_FEATURES + CUSTOMER_FEATURES


def load_data(path: Path = TRAIN_ORDERS) -> pd.DataFrame:
    orders = pd.read_parquet(path)
    join_keys = ["customer_id", "event_timestamp"]
    store = FeatureStore(repo_path=str(FEAST_REPO))
    # Feast File Store возвращает один срез на покупателя и время заказа.
    history = store.get_historical_features(
        entity_df=orders[join_keys].drop_duplicates(), features=CUSTOMER_FEATURE_REFS
    ).to_df()
    data = orders.merge(history, on=join_keys, how="left", validate="many_to_one")
    if data[CUSTOMER_FEATURES].isna().any().any():
        raise ValueError(f"Feast не вернул все исторические признаки для {path}")
    return data.sort_values(["event_timestamp", "order_id"], ignore_index=True)


def class_weight(y: pd.Series) -> float:
    return float((y == 0).sum() / (y == 1).sum())


def fit_model(X, y, params, iterations, seed) -> CatBoostClassifier:
    model = CatBoostClassifier(
        **params,
        iterations=iterations,
        scale_pos_weight=class_weight(y),
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
        thread_count=2,
    )
    return model.fit(X, y)


def run_hpo_study(n_trials: int = 5, *, evaluate_holdout: bool = False, seed: int = 42):
    if n_trials < 1:
        raise ValueError("Число trials должно быть положительным")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    data = load_data()
    X = data[FEATURE_COLS].astype("float64")
    y = data["is_fraud"]

    fast = os.getenv("HPO_FAST") == "1"
    n_splits = 2 if fast else 3
    iterations = 12 if fast else 300
    if y.isna().any() or set(y.unique()) != {0, 1} or y.value_counts().min() < n_splits:
        raise ValueError(f"Нужно минимум {n_splits} заказов каждого класса для CV")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    with mlflow.start_run(run_name="optuna_study_master") as parent_run:
        mlflow.log_params(
            {
                "n_trials": n_trials,
                "cv_folds": n_splits,
                "iterations": iterations,
                "random_seed": seed,
                "scale_pos_weight": class_weight(y),
                "train_rows": len(X),
            }
        )
        if "dataset_source" in data:
            sources = sorted(data["dataset_source"].astype(str).unique())
            mlflow.set_tag("dataset_source", ", ".join(sources))

        def objective(trial: optuna.Trial) -> float:
            params = {
                "depth": trial.suggest_int("depth", 4, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            }

            with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
                mlflow.log_params(params)
                scores = []
                for train_index, val_index in cv.split(X, y):
                    train_X, train_y = X.iloc[train_index], y.iloc[train_index]
                    val_X, val_y = X.iloc[val_index], y.iloc[val_index]
                    model = fit_model(train_X, train_y, params, iterations, seed)
                    probabilities = model.predict_proba(val_X)[:, 1]
                    scores.append(average_precision_score(val_y, probabilities))

                mean_score = float(np.mean(scores))
                mlflow.log_metric("val_pr_auc", mean_score)
            return mean_score

        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
        )
        study.optimize(objective, n_trials=n_trials)

        mlflow.log_params({f"best_{key}": value for key, value in study.best_params.items()})
        mlflow.log_metric("best_pr_auc", study.best_value)
        model = fit_model(X, y, study.best_params, iterations, seed)

        if evaluate_holdout:
            test = load_data(TEST_ORDERS)
            test_X = test[FEATURE_COLS].astype("float64")
            test_y = test["is_fraud"]
            probabilities = model.predict_proba(test_X)[:, 1]
            mlflow.log_param("test_rows", len(test_X))
            mlflow.log_metrics(
                {
                    "test_pr_auc": average_precision_score(test_y, probabilities),
                    "test_roc_auc": roc_auc_score(test_y, probabilities),
                }
            )

        example = X.head(5)
        example_scores = model.predict_proba(example)[:, 1]
        packages = ["mlflow", "cloudpickle", "catboost", "numpy", "pandas"]
        with TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "model.cbm"
            model.save_model(str(model_path))
            model_info = mlflow.pyfunc.log_model(
                name="model",
                python_model=FraudPyFuncModel(),
                artifacts={"catboost_model": str(model_path)},
                code_paths=[str(Path(__file__).resolve().parent)],
                input_example=example,
                signature=infer_signature(example, example_scores),
                pip_requirements=[f"{package}=={version(package)}" for package in packages],
            )

        print(f"Лучший trial: {study.best_trial.number}, PR-AUC (AP): {study.best_value:.4f}")
        print(f"RUN_ID={parent_run.info.run_id}")
        print(f"MODEL_URI={model_info.model_uri}")
        return model_info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_hpo_study(n_trials=args.trials, evaluate_holdout=True, seed=args.seed)
