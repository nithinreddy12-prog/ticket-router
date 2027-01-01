
import os
import json
import yaml
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "params.yaml") as f:
    params = yaml.safe_load(f)

TRAIN_FILE = ROOT / "data/processed/train.csv"
TEST_FILE = ROOT / "data/processed/test.csv"
MODEL_DIR = ROOT / "models"
METRICS_DIR = ROOT / "metrics"

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "sqlite:////content/drive/MyDrive/TicketRouter-FDE/mlflow/mlflow.db"
)

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("ticket-router-fde")


def main():
    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    X_train, y_train = train_df["text"], train_df["queue"]
    X_test, y_test = test_df["text"], test_df["queue"]

    config = params["train"]

    common_params = {
        "max_features": config["max_features"],
        "ngram_min": config["ngram_min"],
        "ngram_max": config["ngram_max"]
    }

    # Define both models
    models = {
        "logistic_regression": Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=common_params["max_features"],
                ngram_range=(
                    common_params["ngram_min"],
                    common_params["ngram_max"]
                ),
                sublinear_tf=True
            )),
            ("classifier", LogisticRegression(
                C=config["logistic_regression"]["C"],
                max_iter=config["logistic_regression"]["max_iter"],
                random_state=42
            ))
        ]),

        "random_forest": Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=common_params["max_features"],
                ngram_range=(
                    common_params["ngram_min"],
                    common_params["ngram_max"]
                ),
                sublinear_tf=True
            )),
            ("classifier", RandomForestClassifier(
                n_estimators=config["random_forest"]["n_estimators"],
                max_depth=config["random_forest"]["max_depth"],
                min_samples_split=config["random_forest"]["min_samples_split"],
                random_state=config["random_forest"]["random_state"],
                n_jobs=-1
            ))
        ])
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    comparison = {}

    # Train and evaluate both models separately
    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")

        with mlflow.start_run(run_name=model_name):

            mlflow.log_param("model_type", model_name)
            mlflow.log_params(common_params)

            if model_name == "logistic_regression":
                mlflow.log_params(config["logistic_regression"])
            else:
                mlflow.log_params(config["random_forest"])

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            metrics = {
                "accuracy": float(accuracy_score(y_test, predictions)),
                "precision": float(precision_score(
                    y_test, predictions,
                    average="weighted",
                    zero_division=0
                )),
                "recall": float(recall_score(
                    y_test, predictions,
                    average="weighted",
                    zero_division=0
                )),
                "f1_score": float(f1_score(
                    y_test, predictions,
                    average="weighted",
                    zero_division=0
                ))
            }

            mlflow.log_metrics(metrics)

            model_path = MODEL_DIR / f"{model_name}.pkl"

            joblib.dump(model, model_path)

            mlflow.log_artifact(
                str(model_path),
                artifact_path="model"
            )

            mlflow.sklearn.log_model(
              sk_model=model,
              name=f"{model_name}-model",
              skops_trusted_types=["sklearn.tree._tree.Tree"]
           )

            comparison[model_name] = metrics

            print(f"{model_name} evaluation:")
            for name, value in metrics.items():
                print(f"{name}: {value:.4f}")

    # Keep the existing application model path working temporarily
    joblib.dump(
        models["logistic_regression"],
        MODEL_DIR / "ticket_router_model.pkl"
    )

    # Save metrics for DVC comparison
    comparison_path = METRICS_DIR / "model_comparison.json"

    with open(comparison_path, "w") as f:
        json.dump(comparison, f, indent=4)

    print("\nFinal model comparison:")
    print(json.dumps(comparison, indent=4))


if __name__ == "__main__":
    main()
