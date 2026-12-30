
import csv
import json
import random
import sys
from pathlib import Path
from collections import defaultdict, Counter


# Handle large source-code fields
max_field_size = sys.maxsize

while True:
    try:
        csv.field_size_limit(max_field_size)
        break
    except OverflowError:
        max_field_size //= 10


# Project paths
BACKEND_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = BACKEND_DIR / "dataset" / "improved"

INPUT_PATH = DATASET_DIR / "ai_code_detection.csv"

TRAIN_PATH = DATASET_DIR / "improved_train.csv"
TEST_PATH = DATASET_DIR / "improved_test.csv"

REPORT_PATH = DATASET_DIR / "improved_split_report.json"


# Configuration
TEST_SIZE = 0.20
RANDOM_STATE = 42

VALID_LABELS = {
    "Human_written",
    "Ai_generated"
}


def normalize_task(task_name):

    return " ".join(
        (task_name or "").split()
    ).casefold()


def load_and_group_dataset():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_PATH}"
        )

    groups = defaultdict(list)

    total_records = 0

    with open(
        INPUT_PATH,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
            "task_name",
            "task_description",
            "language_name",
            "code",
            "label",
            "generator",
            "source"
        }

        if not required_columns.issubset(
            reader.fieldnames or []
        ):
            raise ValueError(
                "Required dataset columns are missing."
            )

        fieldnames = reader.fieldnames

        for row in reader:

            total_records += 1

            task_name = normalize_task(
                row.get("task_name")
            )

            code = (row.get("code") or "").strip()

            label = (row.get("label") or "").strip()

            if not task_name:
                raise ValueError(
                    f"Missing task name at record {total_records}."
                )

            if not code:
                raise ValueError(
                    f"Empty code at record {total_records}."
                )

            if label not in VALID_LABELS:
                raise ValueError(
                    f"Invalid label: {label}"
                )

            groups[task_name].append(row)

    if not groups:
        raise ValueError("No records found.")

    return groups, fieldnames, total_records


def validate_groups(groups):

    invalid_groups = []

    for task_name, records in groups.items():

        labels = {
            row["label"].strip()
            for row in records
        }

        if labels != VALID_LABELS:
            invalid_groups.append(task_name)

    if invalid_groups:

        raise ValueError(
            f"{len(invalid_groups)} task groups "
            "do not contain both Human and AI samples."
        )


def split_groups(groups):

    group_names = list(groups.keys())

    generator = random.Random(RANDOM_STATE)

    generator.shuffle(group_names)

    test_group_count = round(
        len(group_names) * TEST_SIZE
    )

    if test_group_count == 0:
        raise ValueError("Insufficient groups for testing.")

    test_group_names = set(
        group_names[:test_group_count]
    )

    train_records = []
    test_records = []

    for task_name, records in groups.items():

        if task_name in test_group_names:
            test_records.extend(records)

        else:
            train_records.extend(records)

    return train_records, test_records, test_group_names


def save_dataset(path, records, fieldnames):

    with open(
        path,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="raise"
        )

        writer.writeheader()
        writer.writerows(records)


def get_label_distribution(records):

    return dict(
        Counter(
            row["label"].strip()
            for row in records
        )
    )


def get_source_distribution(records):

    distribution = Counter()

    for row in records:

        key = (
            row["source"].strip(),
            row["label"].strip()
        )

        distribution[key] += 1

    return {
        f"{source} | {label}": count
        for (source, label), count in distribution.items()
    }


def main():

    print("\n========== IMPROVED DATASET SPLITTING ==========")

    groups, fieldnames, total_records = (
        load_and_group_dataset()
    )

    print("Total Records:", total_records)
    print("Unique Task Groups:", len(groups))

    # Verify that each task has both labels
    validate_groups(groups)

    print("\nAll task groups contain Human and AI samples.")

    # Split by task name
    train_records, test_records, test_groups = (
        split_groups(groups)
    )

    train_groups = set(groups.keys()) - test_groups

    # Check group leakage
    overlap = train_groups.intersection(test_groups)

    if overlap:
        raise RuntimeError(
            "Data leakage detected!"
        )

    # Check class availability
    train_labels = get_label_distribution(train_records)
    test_labels = get_label_distribution(test_records)

    if not VALID_LABELS.issubset(train_labels.keys()):
        raise RuntimeError("Training data is missing a class.")

    if not VALID_LABELS.issubset(test_labels.keys()):
        raise RuntimeError("Testing data is missing a class.")

    # Save separate datasets
    save_dataset(
        TRAIN_PATH,
        train_records,
        fieldnames
    )

    save_dataset(
        TEST_PATH,
        test_records,
        fieldnames
    )

    # Generate evaluation report
    report = {
        "total_records": total_records,
        "total_task_groups": len(groups),
        "train_records": len(train_records),
        "test_records": len(test_records),
        "train_task_groups": len(train_groups),
        "test_task_groups": len(test_groups),
        "test_ratio": round(
            len(test_records) / total_records, 4
        ),
        "overlapping_task_groups": len(overlap),
        "train_labels": train_labels,
        "test_labels": test_labels,
        "train_sources": get_source_distribution(train_records),
        "test_sources": get_source_distribution(test_records),
        "random_state": RANDOM_STATE
    }

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    # Display results
    print("\n========== TRAINING DATASET ==========")

    print("Records:", len(train_records))
    print("Task Groups:", len(train_groups))
    print("Labels:", train_labels)

    print("\n========== TESTING DATASET ==========")

    print("Records:", len(test_records))
    print("Task Groups:", len(test_groups))
    print("Labels:", test_labels)

    print("\n========== SOURCE DISTRIBUTION ==========")

    print("\nTraining:")
    print(report["train_sources"])

    print("\nTesting:")
    print(report["test_sources"])

    print("\n========== LEAKAGE CHECK ==========")

    print("Overlapping Task Groups:", len(overlap))

    print("\n========== SAVED FILES ==========")

    print("Training:", TRAIN_PATH)
    print("Testing:", TEST_PATH)
    print("Report:", REPORT_PATH)

    print("\nIMPROVED DATASET SPLITTING COMPLETED!")


if __name__ == "__main__":
    main()
