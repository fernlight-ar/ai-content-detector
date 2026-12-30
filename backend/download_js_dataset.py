
import csv
import json
import time
from urllib.request import urlopen
from pathlib import Path

URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=isThisYouLLM%2FH-AIRosettaMP"
    "&config=default&split=train"
)

output = Path(__file__).parent / "dataset" / "javascript_dataset_with_metadata.csv"
output.parent.mkdir(parents=True, exist_ok=True)

counts = {
    "Human_written": 0,
    "Ai_generated": 0
}

limit = 1000

with open(output, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "code",
        "language",
        "target",
        "task_name",
        "task_url"
    ])

    for offset in range(39000, 48200, 100):

        if all(count >= limit for count in counts.values()):
            break

        url = f"{URL}&offset={offset}&length=100"

        try:
            with urlopen(url, timeout=60) as response:
                data = json.load(response)

            for item in data["rows"]:

                row = item["row"]

                if row["language_name"] != "JavaScript":
                    continue

                target = row["target"]
                code = row.get("code")

                if target not in counts or not code:
                    continue

                if counts[target] >= limit:
                    continue

                writer.writerow([
                    code,
                    "JavaScript",
                    target,
                    row.get("task_name", ""),
                    row.get("task_url", "")
                ])

                counts[target] += 1

            print(f"Offset {offset}: {counts}")
            file.flush()
            time.sleep(1)

        except Exception as e:
            print(f"Error at offset {offset}: {e}")

print("\nDataset saved:", output)
print("Final counts:", counts)
