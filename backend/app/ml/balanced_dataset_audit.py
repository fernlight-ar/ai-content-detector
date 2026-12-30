
import csv
import sys
from pathlib import Path
from collections import Counter, defaultdict


# Support large source-code fields
limit = sys.maxsize

while True:
    try:
        csv.field_size_limit(limit)
        break
    except OverflowError:
        limit //= 10


# Dataset paths
BACKEND_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = BACKEND_DIR / "dataset" / "improved"

TRAIN_PATH = DATASET_DIR / "improved_train_balanced.csv"
TEST_PATH = DATASET_DIR / "improved_test_balanced.csv"

VALID_LABELS = {"Human_written", "Ai_generated"}


def normalize(value):
    return " ".join((value or "").split()).casefold()


def load_records(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    records = []

    required_columns = {
        "task_name",
        "code",
        "label",
        "source"
    }

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        if not required_columns.issubset(
            reader.fieldnames or []
        ):
            raise ValueError(
                f"Required columns missing in {path.name}"
            )

        for row in reader:

            task = normalize(row.get("task_name"))
            source = normalize(row.get("source"))
            label = (row.get("label") or "").strip()
            code = (row.get("code") or "").strip()

            if not task or not source or not code:
                raise ValueError(
                    f"Invalid record found in {path.name}"
                )

            if label not in VALID_LABELS:
                raise ValueError(
                    f"Invalid label: {label}"
                )

            records.append({
                "task": task,
                "source": source,
                "label": label
            })

    return records


def audit_label_balance(records, dataset_name):

    labels = Counter(
        row["label"] for row in records
    )

    source_labels = Counter(
        (row["source"], row["label"])
        for row in records
    )

    task_groups = defaultdict(Counter)

    for row in records:

        key = (row["source"], row["task"])

        task_groups[key][row["label"]] += 1

    imbalanced_groups = []

    for key, counts in task_groups.items():

        human_count = counts["Human_written"]
        ai_count = counts["Ai_generated"]

        if human_count != ai_count:
            imbalanced_groups.append(
                (key, human_count, ai_count)
            )

    print(f"\n========== {dataset_name.upper()} AUDIT ==========")

    print("Total Records:", len(records))
    print("Unique Tasks:", len({
        row["task"] for row in records
    }))

    print("\nLabel Distribution:")

    for label in sorted(VALID_LABELS):
        print(f"{label}: {labels[label]}")

    print("\nSource-wise Distribution:")

    for (source, label), count in sorted(
        source_labels.items()
    ):
        print(f"{source} | {label}: {count}")

    print("\nSource-Task Groups:", len(task_groups))

    print(
        "Imbalanced Source-Task Groups:",
        len(imbalanced_groups)
    )

    return {
        "labels": labels,
        "source_labels": source_labels,
        "task_groups": task_groups,
        "imbalanced_groups": imbalanced_groups
    }


def main():

    print("\n========== BALANCED DATASET QUALITY AUDIT ==========")

    train_records = load_records(TRAIN_PATH)
    test_records = load_records(TEST_PATH)

    train_result = audit_label_balance(
        train_records,
        "Training Dataset"
    )

    test_result = audit_label_balance(
        test_records,
        "Testing Dataset"
    )

    # Check task leakage across datasets
    train_tasks = {
        row["task"] for row in train_records
    }

    test_tasks = {
        row["task"] for row in test_records
    }

    overlapping_tasks = train_tasks.intersection(
        test_tasks
    )

    print("\n========== DATA LEAKAGE CHECK ==========")

    print(
        "Overlapping Task Names:",
        len(overlapping_tasks)
    )

    # Final validation
    checks = {
        "Training labels balanced": (
            train_result["labels"]["Human_written"]
            == train_result["labels"]["Ai_generated"]
        ),

        "Testing labels balanced": (
            test_result["labels"]["Human_written"]
            == test_result["labels"]["Ai_generated"]
        ),

        "Training source-task groups balanced": (
            len(train_result["imbalanced_groups"]) == 0
        ),

        "Testing source-task groups balanced": (
            len(test_result["imbalanced_groups"]) == 0
        ),

        "No task overlap": (
            len(overlapping_tasks) == 0
        )
    }

    print("\n========== FINAL VALIDATION ==========")

    for check_name, passed in checks.items():

        print(
            f"{check_name}:",
            "PASSED" if passed else "FAILED"
        )

    if all(checks.values()):
        print("\nBALANCED DATASET AUDIT PASSED!")
    else:
        print("\nAUDIT NEEDS ATTENTION!")

    print("\n========== AUDIT COMPLETED ==========")


if __name__ == "__main__":
    main()
