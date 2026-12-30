import csv
from pathlib import Path
from collections import defaultdict, Counter


# Dataset locations
BACKEND_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = BACKEND_DIR / "dataset"

DATASET_FILES = {
    "Original Dataset": DATASET_DIR / "dataset.csv",
    "Training Dataset": DATASET_DIR / "train_dataset.csv",
    "Testing Dataset": DATASET_DIR / "test_dataset.csv"
}


def analyze_source_bias(file_path):

    source_labels = defaultdict(Counter)
    total_records = 0

    with open(
        file_path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            source = (row.get("Source") or "").strip()
            label = (row.get("Generated") or "").strip().lower()

            if not source or label not in {"ai", "human"}:
                continue

            source_labels[source][label] += 1
            total_records += 1

    print("\nTotal Valid Records:", total_records)

    print("\nSource-wise Label Distribution:")

    perfectly_associated = True

    for source, labels in sorted(source_labels.items()):

        ai_count = labels["ai"]
        human_count = labels["human"]

        total = ai_count + human_count

        ai_percentage = (ai_count / total) * 100
        human_percentage = (human_count / total) * 100

        print(f"\nSource: {source}")
        print("AI-labelled:", ai_count)
        print("Human-labelled:", human_count)

        print(f"AI percentage: {ai_percentage:.2f}%")
        print(f"Human percentage: {human_percentage:.2f}%")

        if ai_count > 0 and human_count > 0:
            perfectly_associated = False

    return perfectly_associated


def main():

    print("\n========== SOURCE BIAS ANALYSIS ==========")

    results = {}

    for dataset_name, file_path in DATASET_FILES.items():

        print(f"\n\n========== {dataset_name.upper()} ==========")

        if not file_path.exists():
            print("Dataset file not found:", file_path)
            continue

        results[dataset_name] = analyze_source_bias(file_path)

    print("\n========== FINAL OBSERVATION ==========")

    for dataset_name, associated in results.items():

        if associated:
            print(
                f"{dataset_name}: Source and label "
                "are perfectly associated."
            )
        else:
            print(
                f"{dataset_name}: At least one source "
                "contains both labels."
            )

    print("\nSOURCE BIAS CHECK COMPLETED!")


if __name__ == "__main__":
    main()