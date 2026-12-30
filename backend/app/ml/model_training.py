import csv
import json
from pathlib import Path
from collections import Counter

import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# Project paths
BACKEND_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = BACKEND_DIR / "dataset"

TRAIN_PATH = DATASET_DIR / "train_dataset.csv"
TEST_PATH = DATASET_DIR / "test_dataset.csv"

MODEL_DIR = BACKEND_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# Supported programming languages
LANGUAGES = ["Python", "Java", "C", "C++"]


def load_csv(path):

    records = []

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            code = (row.get("Sample_Code") or "").strip()
            label = (row.get("Generated") or "").strip().lower()
            language = (row.get("Language") or "").strip()

            if not code:
                continue

            if label not in {"human", "ai"}:
                continue

            records.append({
                "code": code,
                "label": label,
                "language": language,
                "source": row.get("Source", "")
            })

    return records


def create_model():

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 5),
                max_features=50000,
                min_df=2,
                sublinear_tf=True,
                dtype="float32"
            )
        ),

        (
            "classifier",
            LogisticRegression(
                max_iter=1500,
                class_weight="balanced",
                random_state=42
            )
        )
    ])


def train_language_model(language, train_data, test_data):

    print(f"\n========== {language.upper()} MODEL ==========")

    # Filter samples by programming language
    train_records = [
        item for item in train_data
        if item["language"].lower() == language.lower()
    ]

    test_records = [
        item for item in test_data
        if item["language"].lower() == language.lower()
    ]

    if not train_records or not test_records:
        print("Insufficient data. Skipping model.")
        return None

    X_train = [item["code"] for item in train_records]
    y_train = [item["label"] for item in train_records]

    X_test = [item["code"] for item in test_records]
    y_test = [item["label"] for item in test_records]

    if len(set(y_train)) < 2 or len(set(y_test)) < 2:
        print("Both classes are required for training and testing.")
        return None

    # Display source-label distribution
    print("\nTraining Source Distribution:")

    for source, count in Counter(
        (item["source"], item["label"])
        for item in train_records
    ).items():

        print(f"{source[0]} - {source[1]}: {count}")

    # Create and train model
    model = create_model()

    print("\nTraining model...")

    model.fit(X_train, y_train)

    # Generate predictions
    predictions = model.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        pos_label="ai",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        pos_label="ai",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        pos_label="ai",
        zero_division=0
    )

    print("\nModel Evaluation:")

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"AI Precision: {precision * 100:.2f}%")
    print(f"AI Recall: {recall * 100:.2f}%")
    print(f"AI F1-score: {f1 * 100:.2f}%")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=["human", "ai"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")

    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=["human", "ai"]
        )
    )

    # Save trained model
    model_path = MODEL_DIR / f"{language.lower()}_model.joblib"

    joblib.dump(model, model_path)

    print("\nModel saved:", model_path)

    return {
        "language": language,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "training_samples": len(X_train),
        "testing_samples": len(X_test)
    }


def main():

    print("\n========== AI CODE DETECTOR TRAINING ==========")

    train_data = load_csv(TRAIN_PATH)
    test_data = load_csv(TEST_PATH)

    print("Training Samples:", len(train_data))
    print("Testing Samples:", len(test_data))

    results = []

    for language in LANGUAGES:

        result = train_language_model(
            language,
            train_data,
            test_data
        )

        if result:
            results.append(result)

    # Save evaluation results
    report_path = MODEL_DIR / "evaluation_report.json"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(results, file, indent=4)

    print("\n========== TRAINING COMPLETED ==========")

    print("Models Created:", len(results))

    print("Evaluation Report:", report_path)


if __name__ == "__main__":
    main()