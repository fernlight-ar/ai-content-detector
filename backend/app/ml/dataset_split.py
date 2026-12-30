import csv
import random
from pathlib import Path
from collections import defaultdict, Counter


# Define file paths
BACKEND_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = BACKEND_DIR / "dataset" / "cleaned_dataset.csv"

TRAIN_PATH = BACKEND_DIR / "dataset" / "train_dataset.csv"

TEST_PATH = BACKEND_DIR / "dataset" / "test_dataset.csv"


# Split configuration
TEST_SIZE = 0.20
RANDOM_STATE = 42


def split_dataset():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {INPUT_PATH}"
        )

    records = []
    groups = defaultdict(list)

    # Read cleaned dataset
    with open(
        INPUT_PATH,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames

        required_columns = {
            "problem_id",
            "Sample_Code",
            "Generated",
            "Language",
            "Source"
        }

        if not required_columns.issubset(fieldnames or []):
            raise ValueError("Required columns are missing.")

        for row_number, row in enumerate(reader):

            code = (row["Sample_Code"] or "").strip()
            label = (row["Generated"] or "").strip().lower()
            language = (row["Language"] or "").strip()

            if not code or label not in {"human", "ai"}:
                continue

            # Keep related programming problems together
            problem_id = (row["problem_id"] or "").strip()

            if not problem_id:
                problem_id = f"unique_record_{row_number}"

            groups[problem_id].append(row)
            records.append(row)

    if not records:
        raise ValueError("No valid records found.")

    # Calculate target test records
    total_records = len(records)
    target_test_records = round(total_records * TEST_SIZE)

    # Shuffle groups using a fixed random seed
    group_ids = list(groups.keys())

    random_generator = random.Random(RANDOM_STATE)
    random_generator.shuffle(group_ids)

    test_records = []
    test_groups = set()

    # Select groups while approaching the target size
    for group_id in group_ids:

        if len(test_records) >= target_test_records:
            break

        group_records = groups[group_id]

        current_count = len(test_records)
        new_count = current_count + len(group_records)

        current_difference = abs(
            target_test_records - current_count
        )

        new_difference = abs(
            target_test_records - new_count
        )

        if new_difference <= current_difference:

            test_records.extend(group_records)
            test_groups.add(group_id)

    # Remaining groups become training data
    train_records = [
        row
        for row in records
        if (
            (row["problem_id"] or "").strip()
            or f"unique_record_{records.index(row)}"
        ) not in test_groups
    ]

    # Correct train assignment using original grouping
    train_records = [
        row
        for group_id, group_rows in groups.items()
        if group_id not in test_groups
        for row in group_rows
    ]

    # Save training and testing datasets
    with open(
        TRAIN_PATH,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(train_records)

    with open(
        TEST_PATH,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(test_records)

    # Display distributions
    train_labels = Counter(
        row["Generated"].strip().lower()
        for row in train_records
    )

    test_labels = Counter(
        row["Generated"].strip().lower()
        for row in test_records
    )

    train_languages = Counter(
        row["Language"].strip()
        for row in train_records
    )

    test_languages = Counter(
        row["Language"].strip()
        for row in test_records
    )

    # Verify problem separation
    train_groups = set(groups.keys()) - test_groups

    overlap = train_groups.intersection(test_groups)

    print("\n========== DATASET SPLIT REPORT ==========")

    print("Total Records:", total_records)
    print("Unique Problem Groups:", len(groups))

    print("\nTraining Dataset:")
    print("Records:", len(train_records))
    print("Labels:", train_labels)
    print("Languages:", train_languages)

    print("\nTesting Dataset:")
    print("Records:", len(test_records))
    print("Labels:", test_labels)
    print("Languages:", test_languages)

    print("\nData Leakage Check:")
    print("Overlapping Problem Groups:", len(overlap))

    print("\nTraining Dataset Saved:", TRAIN_PATH)
    print("Testing Dataset Saved:", TEST_PATH)

    print("\n========== DATASET SPLITTING COMPLETED ==========")


if __name__ == "__main__":
    split_dataset()