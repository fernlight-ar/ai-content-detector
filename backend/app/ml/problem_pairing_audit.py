import csv
from pathlib import Path
from collections import defaultdict, Counter


# Dataset location
BACKEND_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    BACKEND_DIR / "dataset" / "cleaned_dataset.csv"
)


def audit_problem_pairs():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    # Store labels for each language and problem ID
    problem_groups = defaultdict(set)

    language_stats = defaultdict(Counter)

    total_records = 0
    missing_problem_ids = 0

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        if "problem_id" not in (reader.fieldnames or []):
            raise ValueError(
                "The dataset does not contain problem_id column."
            )

        for row in reader:

            total_records += 1

            language = (
                row.get("Language") or ""
            ).strip()

            label = (
                row.get("Generated") or ""
            ).strip().lower()

            problem_id = (
                row.get("problem_id") or ""
            ).strip()

            if label not in {"human", "ai"}:
                continue

            if not problem_id:
                missing_problem_ids += 1
                language_stats[language]["missing_id"] += 1
                continue

            key = (
                language.lower(),
                problem_id
            )

            problem_groups[key].add(label)

            language_stats[language]["records"] += 1

    # Analyze matching problems
    paired_groups = Counter()
    ai_only_groups = Counter()
    human_only_groups = Counter()

    for (language, problem_id), labels in problem_groups.items():

        if labels == {"human", "ai"}:
            paired_groups[language] += 1

        elif labels == {"ai"}:
            ai_only_groups[language] += 1

        elif labels == {"human"}:
            human_only_groups[language] += 1

    print("\n========== PROBLEM PAIRING AUDIT ==========")

    print("Total Dataset Records:", total_records)

    print("Records with Missing Problem IDs:", missing_problem_ids)

    print("Unique Language-Problem Groups:", len(problem_groups))

    print("\nLanguage-wise Pairing Results:")

    languages = sorted({
        language for language, _ in problem_groups.keys()
    })

    for language in languages:

        print(f"\nLanguage: {language}")

        print(
            "Matched Human + AI Problems:",
            paired_groups[language]
        )

        print(
            "AI-only Problems:",
            ai_only_groups[language]
        )

        print(
            "Human-only Problems:",
            human_only_groups[language]
        )

    total_paired = sum(paired_groups.values())

    print("\n========== FINAL SUMMARY ==========")

    print("Total Matched Problem Groups:", total_paired)

    print("Total Unique Problem Groups:", len(problem_groups))

    if total_paired > 0:
        print(
            "Matching IDs exist across both labels."
        )
    else:
        print(
            "No matching Human-AI problem groups found."
        )

    print("\nPROBLEM PAIRING AUDIT COMPLETED!")


if __name__ == "__main__":
    audit_problem_pairs()