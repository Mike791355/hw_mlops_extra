"""Обёртка CatBoost для MLflow."""

import mlflow.pyfunc


class FraudPyFuncModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from catboost import CatBoostClassifier

        self.model = CatBoostClassifier()
        self.model.load_model(context.artifacts["catboost_model"])

    def predict(self, context, model_input):
        features = model_input[self.model.feature_names_]
        return self.model.predict_proba(features)[:, 1]
