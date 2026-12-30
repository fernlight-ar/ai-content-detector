import csv
from pathlib import Path
from collections import Counter


# Locate the backend folder
BACKEND_DIR = Path(__file__).resolve().parents[2]

# Dataset location
DATASET_PATH = BACKEND_DIR / "dataset" / "dataset.csv"


def load_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    dataset = []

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
            raise ValueError("Dataset columns are incorrect.")

        for row in reader:

            code = (row["Sample_Code"] or "").strip()
            label = (row["Generated"] or "").strip().lower()
            language = (row["Language"] or "").strip()
            source = (row["Source"] or "").strip()

            if not code:
                continue

            if label not in ["human", "ai"]:
                continue

            dataset.append({
                "code": code,
                "label": label,
                "language": language,
                "source": source,
                "problem_id": row.get("problem_id", "")
            })

    if not dataset:
        raise ValueError("No valid dataset records found.")

    return dataset


def display_dataset_summary(dataset):

    labels = Counter(item["label"] for item in dataset)
    languages = Counter(item["language"] for item in dataset)

    print("\n========== DATASET SUMMARY ==========")

    print("Total Samples:", len(dataset))

    print("\nLabel Distribution:")
    print(labels)

    print("\nProgramming Languages:")
    print(languages)

    print("\nFirst Sample:")
    print("Language:", dataset[0]["language"])
    print("Label:", dataset[0]["label"])
    print("Code Preview:")
    print(dataset[0]["code"][:200])


if __name__ == "__main__":

    data = load_dataset()

    display_dataset_summary(data)