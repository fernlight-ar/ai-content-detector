
import csv
import json
import sys
from pathlib import Path
from collections import Counter

from feature_extraction import CharacterTfidfVectorizer
from sparse_logistic_regression import SparseLogisticRegression


# Handle large code samples
limit = sys.maxsize

while True:
    try:
        csv.field_size_limit(limit)
        break
    except OverflowError:
        limit //= 10


# Project paths
BACKEND_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = BACKEND_DIR / "dataset"

TRAIN_PATH = DATASET_DIR / "javascript_train.csv"
TEST_PATH = DATASET_DIR / "javascript_test.csv"

MODEL_DIR = BACKEND_DIR / "models" / "javascript"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# Training configuration
RANDOM_STATE = 42
EPOCHS = 10


def load_dataset(path):

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    records = []

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
            "code",
            "target",
            "task_name"
        }

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError("Required dataset columns are missing.")

        for row in reader:

            code = (row["code"] or "").strip()
            label = (row["target"] or "").strip()
            task = (row["task_name"] or "").strip()

            if not code or not task:
                continue

            if label == "Human_written":
                standard_label = "human"

            elif label == "Ai_generated":
                standard_label = "ai"

            else:
                raise ValueError(f"Invalid label: {label}")

            records.append({
                "code": code,
                "label": standard_label,
                "task": task
            })

    if not records:
        raise ValueError(f"No valid records found: {path}")

    return records


def evaluate_model(actual, predicted):

    tp = sum(a == "ai" and p == "ai" for a, p in zip(actual, predicted))
    tn = sum(a == "human" and p == "human" for a, p in zip(actual, predicted))
    fp = sum(a == "human" and p == "ai" for a, p in zip(actual, predicted))
    fn = sum(a == "ai" and p == "human" for a, p in zip(actual, predicted))

    total = len(actual)

    accuracy = (tp + tn) / total if total else 0
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "samples": total,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn
    }


def save_vectorizer(vectorizer):

    vectorizer_path = MODEL_DIR / "javascript_vectorizer.json"

    data = {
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

    with open(vectorizer_path, "w", encoding="utf-8") as file:
        json.dump(data, file)

    print("Vectorizer saved:", vectorizer_path)


def main():

    print("\n========== JAVASCRIPT MODEL TRAINING ==========")

    # Step 1: Load datasets
    train_records = load_dataset(TRAIN_PATH)
    test_records = load_dataset(TEST_PATH)

    print("\nTraining records:", len(train_records))
    print("Testing records:", len(test_records))

    # Step 2: Verify task separation
    train_tasks = {
        " ".join(row["task"].split()).casefold()
        for row in train_records
    }

    test_tasks = {
        " ".join(row["task"].split()).casefold()
        for row in test_records
    }

    overlap = train_tasks.intersection(test_tasks)

    if overlap:
        raise ValueError(
            f"Data leakage detected: {len(overlap)} overlapping tasks."
        )

    print("Overlapping tasks:", len(overlap))

    # Step 3: Prepare data
    X_train = [row["code"] for row in train_records]
    y_train = [row["label"] for row in train_records]

    X_test = [row["code"] for row in test_records]
    y_test = [row["label"] for row in test_records]

    print("\nTraining labels:", Counter(y_train))
    print("Testing labels:", Counter(y_test))

    # Step 4: Feature extraction
    print("\n========== FEATURE EXTRACTION ==========")

    vectorizer = CharacterTfidfVectorizer(
        ngram_range=(2, 5),
        max_features=8000,
        min_df=2
    )

    train_features = vectorizer.fit_transform(X_train)
    test_features = vectorizer.transform(X_test)

    print("Vocabulary size:", len(vectorizer.vocabulary))

    # Step 5: Model training
    print("\n========== MODEL TRAINING ==========")

    model = SparseLogisticRegression(
        learning_rate=0.05,
        epochs=EPOCHS,
        l2=0.001,
        random_state=RANDOM_STATE
    )

    model.fit(train_features, y_train)

    # Step 6: Evaluation
    print("\n========== MODEL EVALUATION ==========")

    predictions = [
        model.predict_one(features)
        for features in test_features
    ]

    metrics = evaluate_model(y_test, predictions)

    for name, value in metrics.items():
        print(f"{name}: {value}")

    # Step 7: Save model
    print("\n========== SAVING MODEL ==========")

    model_path = MODEL_DIR / "javascript_model.json"

    model.save(model_path)
    save_vectorizer(vectorizer)

    # Step 8: Save report
    report = {
        "model": "JavaScript Sparse Logistic Regression",
        "training_samples": len(train_records),
        "testing_samples": len(test_records),
        "training_tasks": len(train_tasks),
        "testing_tasks": len(test_tasks),
        "overlapping_tasks": len(overlap),
        "vocabulary_size": len(vectorizer.vocabulary),
        "epochs": EPOCHS,
        "overall_metrics": metrics,
        "input_language": "JavaScript",
        "dataset": "H-AIRosettaMP",
        "limitations": (
            "Experimental classifier. Dataset source and task "
            "characteristics may influence predictions. Scores "
            "are not verified authorship probabilities."
        )
    }

    report_path = MODEL_DIR / "javascript_evaluation_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nEvaluation report saved:", report_path)

    print("\n========== JAVASCRIPT TRAINING COMPLETED ==========")


if __name__ == "__main__":
    main()
