
import json
from pathlib import Path

import pandas as pd

from router import process_task

TYPE_MAPPING = {
    "Classification": "Classification",
    "Extraction": "Extraction",
    "Summarisation": "Summarisation",
    "Q&A": "Q&A"
}


def evaluate_dataset():

    path = Path("data/evaluation_dataset.json")

    with path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    results = []

    for item in dataset:

        print(
            f"Evaluating test case {item['id']}"
        )

        result = process_task(
            TYPE_MAPPING[item["type"]],
            item["input"]
        )

        expected = item["expected"].lower()
        answer = result["answer"].lower()

        # Simple keyword-based evaluation.
        # This is a proxy, not a human-verified accuracy score.
        passed = expected in answer

        results.append({
            "id": item["id"],
            "task_type": item["type"],
            "expected": item["expected"],
            "actual": result["answer"],
            "model": result["model_used"],
            "confidence": result["confidence"],
            "passed": passed,
            "cost": result["actual_cost"]
        })

    df = pd.DataFrame(results)

    accuracy = (
        df["passed"].mean() * 100
    )

    print("\n===== EVALUATION RESULTS =====")

    print(f"Total tests: {len(df)}")

    print(
        f"Keyword-match score: {accuracy:.2f}%"
    )

    print(
        f"Total API cost: ${df['cost'].sum():.6f}"
    )

    print("\nModel usage:")

    print(
        df["model"].value_counts()
    )

    df.to_csv(
        "evaluation_results.csv",
        index=False
    )

    return df


if __name__ == "__main__":
    evaluate_dataset()
