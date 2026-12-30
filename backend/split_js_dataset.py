
import csv
import random
from pathlib import Path
from collections import Counter, defaultdict

BASE_DIR = Path(__file__).parent

input_file = BASE_DIR / "dataset" / "javascript_dataset_with_metadata.csv"
train_file = BASE_DIR / "dataset" / "javascript_train.csv"
test_file = BASE_DIR / "dataset" / "javascript_test.csv"

# Read dataset
with open(input_file, "r", encoding="utf-8", newline="") as file:
    rows = list(csv.DictReader(file))

if not rows:
    raise ValueError("Dataset is empty.")

# Group samples by task
task_groups = defaultdict(list)

for row in rows:
    task_groups[row["task_name"]].append(row)

# Shuffle task names
task_names = list(task_groups.keys())

random.Random(42).shuffle(task_names)

# Assign approximately 80% tasks to training
train_task_count = int(len(task_names) * 0.80)

train_tasks = set(task_names[:train_task_count])
test_tasks = set(task_names[train_task_count:])

# Build datasets
train_rows = []
test_rows = []

for task_name, samples in task_groups.items():

    if task_name in train_tasks:
        train_rows.extend(samples)
    else:
        test_rows.extend(samples)

# Check task overlap
overlap = train_tasks.intersection(test_tasks)

if overlap:
    raise ValueError("Task leakage detected!")

# Check labels
required_labels = {"Human_written", "Ai_generated"}

if {row["target"] for row in train_rows} != required_labels:
    raise ValueError("Training split does not contain both labels.")

if {row["target"] for row in test_rows} != required_labels:
    raise ValueError("Testing split does not contain both labels.")

# Save datasets
fieldnames = [
    "code",
    "language",
    "target",
    "task_name",
    "task_url"
]

for output_file, dataset in [
    (train_file, train_rows),
    (test_file, test_rows)
]:

    with open(output_file, "w", encoding="utf-8", newline="") as file:

        writer = csv.DictWriter(file, fieldnames=fieldnames)

        writer.writeheader()
        writer.writerows(dataset)

# Report
print("\n========== JAVASCRIPT DATASET SPLIT ==========")

print("Total samples:", len(rows))

print("\nTraining samples:", len(train_rows))
print("Testing samples:", len(test_rows))

print("\nTraining tasks:", len(train_tasks))
print("Testing tasks:", len(test_tasks))

print("\nTraining labels:", Counter(r["target"] for r in train_rows))
print("Testing labels:", Counter(r["target"] for r in test_rows))

print("\nOverlapping tasks:", len(overlap))

print("\nTraining file:", train_file)
print("Testing file:", test_file)

print("\nDATASET SPLIT COMPLETED!")
