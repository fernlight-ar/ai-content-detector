
import csv
import sys
import random
from pathlib import Path
from collections import defaultdict, Counter


# Support large source-code fields
limit = sys.maxsize

while True:
    try:
        csv.field_size_limit(limit)
        break
    except OverflowError:
        limit //= 10


# Paths
BACKEND_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = BACKEND_DIR / "dataset" / "improved"

TRAIN_INPUT = DATASET_DIR / "improved_train.csv"
TEST_INPUT = DATASET_DIR / "improved_test.csv"

TRAIN_OUTPUT = DATASET_DIR / "improved_train_balanced.csv"
TEST_OUTPUT = DATASET_DIR / "improved_test_balanced.csv"

SEED = 42


def normalize(value):
    return " ".join((value or "").split()).casefold()


def balance_dataset(input_path, output_path, seed):

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    groups = defaultdict(
        lambda: {
            "Human_written": [],
            "Ai_generated": []
        }
    )

    with open(
        input_path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames

        required = {
            "task_name",
            "code",
            "label",
            "source"
        }

        if not required.issubset(fieldnames or []):
            raise ValueError("Required columns are missing.")

        for row in reader:

            task = normalize(row["task_name"])
            source = normalize(row["source"])
            label = row["label"].strip()

            if not task or not source:
                raise ValueError(
                    "Missing task name or source."
                )

            if label not in {
                "Human_written",
                "Ai_generated"
            }:
                raise ValueError(
                    f"Invalid label: {label}"
                )

            if not (row["code"] or "").strip():
                raise ValueError("Empty code record.")

            groups[(source, task)][label].append(row)

    rng = random.Random(seed)

    balanced_records = []
    skipped_groups = 0
    removed_records = 0

    for key, categories in sorted(groups.items()):

        human_records = categories["Human_written"]
        ai_records = categories["Ai_generated"]

        count = min(
            len(human_records),
            len(ai_records)
        )

        if count == 0:
            skipped_groups += 1
            removed_records += (
                len(human_records) + len(ai_records)
            )
            continue

        selected_human = rng.sample(
            human_records, count
        )

        selected_ai = rng.sample(
            ai_records, count
        )

        balanced_records.extend(selected_human)
        balanced_records.extend(selected_ai)

        removed_records += (
            len(human_records)
            + len(ai_records)
            - 2 * count
        )

    rng.shuffle(balanced_records)

    # Save balanced dataset
    with open(
        output_path,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(balanced_records)

    # Calculate source distribution
    distribution = Counter(
        (row["source"], row["label"])
        for row in balanced_records
    )

    labels = Counter(
        row["label"]
        for row in balanced_records
    )

    print("\nInput:", input_path.name)
    print("Original Records:", sum(
        len(items["Human_written"]) +
        len(items["Ai_generated"])
        for items in groups.values()
    ))

    print("Balanced Records:", len(balanced_records))
    print("Removed Records:", removed_records)
    print("Skipped Groups:", skipped_groups)

    print("\nLabel Distribution:")
    print(labels)

    print("\nSource-wise Distribution:")

    for (source, label), count in sorted(
        distribution.items()
    ):
        print(f"{source} | {label}: {count}")

    return len(balanced_records)


def main():

    print("\n========== SOURCE BALANCING ==========")

    train_count = balance_dataset(
        TRAIN_INPUT,
        TRAIN_OUTPUT,
        SEED
    )

    test_count = balance_dataset(
        TEST_INPUT,
        TEST_OUTPUT,
        SEED + 1
    )

    print("\n========== FINAL SUMMARY ==========")

    print("Balanced Training Records:", train_count)
    print("Balanced Testing Records:", test_count)

    print("\nSaved files:")
    print(TRAIN_OUTPUT)
    print(TEST_OUTPUT)

    print("\nSOURCE BALANCING COMPLETED!")


if __name__ == "__main__":
    main()
