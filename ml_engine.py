
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# --------------------------------------------------
# SENTINELGUARD - AI MODEL ENGINE
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "random_forest_model.joblib"
METRICS_PATH = BASE_DIR / "model_metadata.json"


def train_and_evaluate(df):

    if "Class" not in df.columns:
        raise ValueError("Dataset must contain a 'Class' column.")

    data = df.copy().dropna()

    X = data.drop(columns=["Class"])
    y = pd.to_numeric(data["Class"])

    X = X.apply(pd.to_numeric, errors="raise")

    if set(y.unique()) != {0, 1}:
        raise ValueError(
            "Dataset must contain both fraud and normal transactions."
        )

    print("Dataset loaded:", len(data))
    print("Normal transactions:", int((y == 0).sum()))
    print("Fraudulent transactions:", int((y == 1).sum()))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining transactions:", len(X_train))
    print("Testing transactions:", len(X_test))

    models = {
        "Random Forest": Pipeline([
            ("classifier", RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1
            ))
        ]),

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            ))
        ])
    }

    results = {}
    trained_models = {}

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        results[name] = {
            "Accuracy": float(
                accuracy_score(y_test, predictions)
            ),
            "Precision": float(
                precision_score(
                    y_test, predictions, zero_division=0
                )
            ),
            "Recall": float(
                recall_score(
                    y_test, predictions, zero_division=0
                )
            ),
            "F1-score": float(
                f1_score(
                    y_test, predictions, zero_division=0
                )
            ),
            "ROC-AUC": float(
                roc_auc_score(y_test, probabilities)
            ),
            "Confusion Matrix": confusion_matrix(
                y_test, predictions
            ).tolist()
        }

        trained_models[name] = model

    # ----------------------------------------------
    # SAVE THE TRAINED RANDOM FOREST MODEL
    # ----------------------------------------------

    random_forest = trained_models["Random Forest"]

    joblib.dump(random_forest, MODEL_PATH)

    metadata = {
        "model_name": "Random Forest",
        "model_file": MODEL_PATH.name,
        "dataset": "creditcard.csv",
        "total_transactions": int(len(data)),
        "training_transactions": int(len(X_train)),
        "testing_transactions": int(len(X_test)),
        "features": X.columns.tolist(),
        "metrics": results["Random Forest"]
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nMODEL SAVED SUCCESSFULLY!")
    print("Model:", MODEL_PATH)
    print("Metadata:", METRICS_PATH)

    return results, trained_models


# --------------------------------------------------
# MAIN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":

    dataset_path = BASE_DIR / "creditcard.csv"

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    df = pd.read_csv(dataset_path)

    results, models = train_and_evaluate(df)

    print("\n")
    print("SENTINELGUARD AI MODEL EVALUATION")
    print("=" * 50)

    for model_name, metrics in results.items():

        print(f"\n{model_name}")
        print("-" * 30)

        for metric, value in metrics.items():
            print(f"{metric}: {value}")

    print("\nModel training and evaluation completed!")
    print("Your Random Forest model is ready for dashboard integration!")
