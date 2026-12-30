import csv
import hashlib
from pathlib import Path
from collections import Counter, defaultdict


# Locate the dataset
BACKEND_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = BACKEND_DIR / "dataset" / "dataset.csv"


def audit_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    total_records = 0

    labels = Counter()
    languages = Counter()
    label_language = Counter()
    sources = Counter()

    empty_code = 0
    missing_language = 0
    invalid_labels = 0

    code_hashes = Counter()
    hash_labels = defaultdict(set)

    with open(
        DATASET_PATH,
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
            raise ValueError(
                "Required dataset columns are missing!"
            )

        for row in reader:

            total_records += 1

            code = (row["Sample_Code"] or "").strip()
            label = (row["Generated"] or "").strip().lower()
            language = (row["Language"] or "").strip()
            source = (row["Source"] or "").strip()

            # Check empty code
            if not code:
                empty_code += 1
                continue

            # Check labels
            if label not in {"human", "ai"}:
                invalid_labels += 1
                continue

            # Check language
            if not language:
                missing_language += 1

            labels[label] += 1
            languages[language or "Unknown"] += 1

            label_language[(language or "Unknown", label)] += 1
            sources[source or "Unknown"] += 1

            # Check duplicate code
            code_hash = hashlib.sha256(
                code.encode("utf-8")
            ).hexdigest()

            code_hashes[code_hash] += 1
            hash_labels[code_hash].add(label)

    duplicate_records = sum(
        count - 1 for count in code_hashes.values()
    )

    conflicting_duplicates = sum(
        1 for values in hash_labels.values()
        if len(values) > 1
    )

    print("\n========== DATASET AUDIT REPORT ==========")

    print("\nTotal Records:", total_records)

    print("\nLabel Distribution:")
    for label, count in labels.items():
        print(f"{label}: {count}")

    print("\nLanguage Distribution:")
    for language, count in languages.items():
        print(f"{language}: {count}")

    print("\nLanguage-wise Label Distribution:")
    for (language, label), count in sorted(label_language.items()):
        print(f"{language} - {label}: {count}")

    print("\nSource Distribution:")
    for source, count in sources.items():
        print(f"{source}: {count}")

    print("\nData Quality Checks:")
    print("Empty Code Records:", empty_code)
    print("Missing Language Records:", missing_language)
    print("Invalid Label Records:", invalid_labels)
    print("Duplicate Code Records:", duplicate_records)
    print("Conflicting Duplicate Code Groups:", conflicting_duplicates)

    print("\n========== AUDIT COMPLETED ==========")


if __name__ == "__main__":
    audit_dataset()