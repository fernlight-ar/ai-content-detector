import csv
import json
from pathlib import Path
from collections import Counter

from feature_extraction import CharacterTfidfVectorizer
from sparse_logistic_regression import SparseLogisticRegression


# Project paths
BACKEND_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = BACKEND_DIR / "dataset"
MODEL_DIR = BACKEND_DIR / "models"

TRAIN_PATH = DATASET_DIR / "train_dataset.csv"
TEST_PATH = DATASET_DIR / "test_dataset.csv"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

LANGUAGES = ["Python", "Java", "C", "C++"]


def load_dataset(path):

    records = []

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            code = (row["Sample_Code"] or "").strip()
            label = (row["Generated"] or "").strip().lower()
            language = (row["Language"] or "").strip()

            if code and label in {"ai", "human"}:
                records.append({
                    "code": code,
                    "label": label,
                    "language": language,
                    "source": row.get("Source", "")
                })

    return records


def evaluate_model(actual, predicted):

    true_positive = sum(
        a == "ai" and p == "ai"
        for a, p in zip(actual, predicted)
    )

    true_negative = sum(
        a == "human" and p == "human"
        for a, p in zip(actual, predicted)
    )

    false_positive = sum(
        a == "human" and p == "ai"
        for a, p in zip(actual, predicted)
    )

    false_negative = sum(
        a == "ai" and p == "human"
        for a, p in zip(actual, predicted)
    )

    total = len(actual)

    accuracy = (
        (true_positive + true_negative) / total
        if total else 0
    )

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "true_positive": true_positive,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative
    }


def train_language_model(language, train_data, test_data):

    print(f"\n========== {language.upper()} MODEL ==========")

    train_records = [
        item for item in train_data
        if item["language"].lower() == language.lower()
    ]

    test_records = [
        item for item in test_data
        if item["language"].lower() == language.lower()
    ]

    if not train_records or not test_records:
        print("Insufficient data. Skipping.")
        return None

    X_train = [item["code"] for item in train_records]
    y_train = [item["label"] for item in train_records]

    X_test = [item["code"] for item in test_records]
    y_test = [item["label"] for item in test_records]

    if len(set(y_train)) < 2 or len(set(y_test)) < 2:
        print("Both classes are required.")
        return None

    print("Training Samples:", len(X_train))
    print("Testing Samples:", len(X_test))

    print("\nTraining Labels:", Counter(y_train))
    print("Testing Labels:", Counter(y_test))

    print("\nTraining Source Distribution:")

    print(Counter(
        (item["source"], item["label"])
        for item in train_records
    ))

    # Step 1: Feature Extraction
    print("\nStep 1: Extracting TF-IDF features...")

    vectorizer = CharacterTfidfVectorizer(
        ngram_range=(2, 5),
        max_features=8000,
        min_df=2
    )

    train_features = vectorizer.fit_transform(X_train)

    test_features = vectorizer.transform(X_test)

    print("Vocabulary Size:", len(vectorizer.vocabulary))

    # Step 2: Train Logistic Regression
    print("\nStep 2: Training Logistic Regression...")

    model = SparseLogisticRegression(
        learning_rate=0.05,
        epochs=5,
        l2=0.001,
        random_state=42
    )

    model.fit(train_features, y_train)

    # Step 3: Generate predictions
    print("\nStep 3: Evaluating model...")

    predictions = [
        model.predict_one(features)
        for features in test_features
    ]

    metrics = evaluate_model(y_test, predictions)

    for name, value in metrics.items():

        if isinstance(value, float):
            print(f"{name}: {value * 100:.2f}%")
        else:
            print(f"{name}: {value}")

    # Step 4: Save classifier
    language_key = language.lower()

    model_path = MODEL_DIR / f"{language_key}_model.json"

    model.save(model_path)

    # Step 5: Save vectorizer
    vectorizer_path = (
        MODEL_DIR / f"{language_key}_vectorizer.json"
    )

    vectorizer_data = {
        "ngram_range": list(vectorizer.ngram_range),
        "max_features": vectorizer.max_features,
        "min_df": vectorizer.min_df,
        "vocabulary": vectorizer.vocabulary,
        "idf_values": {
            str(key): value
            for key, value in vectorizer.idf_values.items()
        },
        "is_fitted": vectorizer.is_fitted
    }

    with open(
        vectorizer_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(vectorizer_data, file)

    print("\nClassifier Saved:", model_path)
    print("Vectorizer Saved:", vectorizer_path)

    return {
        "language": language,
        "training_samples": len(X_train),
        "testing_samples": len(X_test),
        **metrics
    }


def main():

    print("\n========== AI CODE DETECTOR ==========")

    train_data = load_dataset(TRAIN_PATH)
    test_data = load_dataset(TEST_PATH)

    print("Total Training Records:", len(train_data))
    print("Total Testing Records:", len(test_data))

    results = []

    for language in LANGUAGES:

        result = train_language_model(
            language,
            train_data,
            test_data
        )

        if result:
            results.append(result)

    report_path = MODEL_DIR / "evaluation_report.json"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(results, file, indent=4)

    print("\n========== TRAINING COMPLETED ==========")

    print("Models Trained:", len(results))
    print("Evaluation Report:", report_path)


if __name__ == "__main__":
    main()