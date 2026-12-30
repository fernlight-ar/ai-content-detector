import csv
from pathlib import Path
from collections import Counter, defaultdict


# Define dataset paths
BACKEND_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = BACKEND_DIR / "dataset" / "dataset.csv"

OUTPUT_PATH = BACKEND_DIR / "dataset" / "cleaned_dataset.csv"


# Supported programming languages
SUPPORTED_LANGUAGES = {
    "python": "Python",
    "java": "Java",
    "c": "C",
    "c++": "C++"
}


def preprocess_dataset():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_PATH}"
        )

    cleaned_records = []
    invalid_records = 0

    duplicate_records = 0
    conflicting_groups = 0

    # Read the original dataset
    with open(
        INPUT_PATH,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
            "Sample_Code",
            "Generated",
            "Language",
            "Source"
        }

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError("Required dataset columns are missing.")

        # Group records to identify duplicate code
        grouped_records = defaultdict(list)

        for row in reader:

            code = row.get("Sample_Code") or ""
            label = (row.get("Generated") or "").strip().lower()
            language = (row.get("Language") or "").strip().lower()
            source = (row.get("Source") or "").strip()

            problem_id = row.get("problem_id", "")

            # Remove empty records
            if not code.strip():
                invalid_records += 1
                continue

            # Validate labels
            if label not in {"human", "ai"}:
                invalid_records += 1
                continue

            # Standardize programming language
            if language not in SUPPORTED_LANGUAGES:
                invalid_records += 1
                continue

            standard_language = SUPPORTED_LANGUAGES[language]

            # Normalize line endings for duplicate checking
            normalized_code = (
                code.replace("\r\n", "\n")
                .replace("\r", "\n")
                .strip()
            )

            key = (
                standard_language,
                normalized_code
            )

            grouped_records[key].append({
                "Sample_Code": code,
                "Generated": label,
                "Language": standard_language,
                "Source": source or "Unknown",
                "problem_id": problem_id
            })

    # Process duplicate groups
    for key, records in grouped_records.items():

        labels = {
            record["Generated"]
            for record in records
        }

        # Exclude contradictory labels
        if len(labels) > 1:
            conflicting_groups += 1
            continue

        # Keep one copy of repeated code
        cleaned_records.append(records[0])

        duplicate_records += len(records) - 1

    # Save cleaned dataset
    fieldnames = [
        "problem_id",
        "Sample_Code",
        "Generated",
        "Language",
        "Source"
    ]

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(cleaned_records)

    # Generate summary
    labels = Counter(
        record["Generated"]
        for record in cleaned_records
    )

    languages = Counter(
        record["Language"]
        for record in cleaned_records
    )

    print("\n========== PREPROCESSING REPORT ==========")

    print("Original Records:", sum(
        len(records) for records in grouped_records.values()
    ) + invalid_records)

    print("Cleaned Records:", len(cleaned_records))
    print("Invalid Records:", invalid_records)
    print("Duplicate Records Removed:", duplicate_records)
    print("Conflicting Groups Removed:", conflicting_groups)

    print("\nCleaned Label Distribution:")
    print(labels)

    print("\nCleaned Language Distribution:")
    print(languages)

    print("\nCleaned Dataset Saved At:")
    print(OUTPUT_PATH)

    print("\n========== PREPROCESSING COMPLETED ==========")


if __name__ == "__main__":
    preprocess_dataset()