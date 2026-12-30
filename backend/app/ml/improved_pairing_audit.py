
import csv
import sys
from pathlib import Path
from collections import defaultdict, Counter


# Increase CSV field size limit
# This allows Python to read large source-code samples.
max_field_size = sys.maxsize

while True:
    try:
        csv.field_size_limit(max_field_size)
        break
    except OverflowError:
        max_field_size //= 10


# Dataset location
BACKEND_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    BACKEND_DIR
    / "dataset"
    / "improved"
    / "ai_code_detection.csv"
)


def normalize(value):
    """Normalize text for consistent comparison."""

    return " ".join(
        (value or "").split()
    ).casefold()


def count_matched_groups(groups):

    matched = 0
    human_only = 0
    ai_only = 0

    for labels in groups.values():

        if (
            "Human_written" in labels
            and "Ai_generated" in labels
        ):
            matched += 1

        elif "Human_written" in labels:
            human_only += 1

        elif "Ai_generated" in labels:
            ai_only += 1

    return matched, human_only, ai_only


def audit_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    # Store label information
    task_groups = defaultdict(set)

    source_task_groups = defaultdict(set)

    description_groups = defaultdict(set)

    label_counts = Counter()
    source_counts = Counter()
    language_counts = Counter()

    source_task_examples = defaultdict(list)

    total_records = 0
    empty_code_records = 0
    missing_task_names = 0
    missing_descriptions = 0

    required_columns = {
        "task_name",
        "task_description",
        "language_name",
        "code",
        "label",
        "generator",
        "source"
    }

    # Read improved dataset
    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        if not required_columns.issubset(
            reader.fieldnames or []
        ):
            raise ValueError(
                "Required dataset columns are missing!"
            )

        for row in reader:

            total_records += 1

            task_name = normalize(row.get("task_name"))
            description = normalize(
                row.get("task_description")
            )

            source = normalize(row.get("source"))
            language = normalize(row.get("language_name"))

            code = (row.get("code") or "").strip()

            label = (
                row.get("label") or ""
            ).strip()

            # Validate label
            if label not in {
                "Human_written",
                "Ai_generated"
            }:
                raise ValueError(
                    f"Unexpected label: {label}"
                )

            if not code:
                empty_code_records += 1

            # Count records
            label_counts[label] += 1
            source_counts[(source, label)] += 1
            language_counts[language] += 1

            # Check task name
            if not task_name:
                missing_task_names += 1
                continue

            # Match using task name
            task_groups[task_name].add(label)

            # Match using source + task name
            source_task_key = (source, task_name)

            source_task_groups[source_task_key].add(
                label
            )

            source_task_examples[source_task_key].append(
                row.get("task_name", "")
            )

            # Match using source + task description
            if description:

                description_key = (
                    source,
                    description
                )

                description_groups[
                    description_key
                ].add(label)

            else:
                missing_descriptions += 1

    # Calculate pairing results
    name_results = count_matched_groups(task_groups)

    source_results = count_matched_groups(
        source_task_groups
    )

    description_results = count_matched_groups(
        description_groups
    )

    # Display audit report
    print("\n========== IMPROVED PAIRING AUDIT ==========")

    print("Total Records:", total_records)
    print("Unique Task Names:", len(task_groups))

    print("Empty Code Records:", empty_code_records)
    print("Missing Task Names:", missing_task_names)
    print("Missing Descriptions:", missing_descriptions)

    print("\n========== LABEL DISTRIBUTION ==========")

    for label, count in label_counts.items():
        print(f"{label}: {count}")

    print("\n========== LANGUAGE DISTRIBUTION ==========")

    for language, count in language_counts.items():
        print(f"{language}: {count}")

    print("\n========== SOURCE DISTRIBUTION ==========")

    for (source, label), count in sorted(
        source_counts.items()
    ):
        print(f"{source} - {label}: {count}")

    print("\n========== TASK NAME MATCHING ==========")

    print("Matched Tasks:", name_results[0])
    print("Human-only Tasks:", name_results[1])
    print("AI-only Tasks:", name_results[2])

    print("\n========== SOURCE + TASK MATCHING ==========")

    print("Matched Groups:", source_results[0])
    print("Human-only Groups:", source_results[1])
    print("AI-only Groups:", source_results[2])

    print("\n========== SOURCE + DESCRIPTION MATCHING ==========")

    print("Matched Groups:", description_results[0])
    print("Human-only Groups:", description_results[1])
    print("AI-only Groups:", description_results[2])

    print("\n========== MATCHED TASK EXAMPLES ==========")

    displayed = 0

    for (source, task_name), labels in sorted(
        source_task_groups.items()
    ):

        if labels == {
            "Human_written",
            "Ai_generated"
        }:

            print(
                "Source:",
                source
            )

            print(
                "Task:",
                source_task_examples[
                    (source, task_name)
                ][0]
            )

            print(
                "Labels:",
                sorted(labels)
            )

            print()

            displayed += 1

            if displayed >= 10:
                break

    print("\n========== AUDIT COMPLETED ==========")


if __name__ == "__main__":
    audit_dataset()
