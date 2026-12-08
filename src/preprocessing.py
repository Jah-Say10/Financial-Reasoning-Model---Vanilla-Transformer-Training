# python -m src.preprocessing

import json
from pathlib import Path

from src.dataset import load_valid_data
from src.ratios import calculate_ratios


OUTPUT_PATH = Path("data/processed/training_dataset.jsonl")


def prepare_example(document):

    X = document["input"]
    Y = document["output"]

    # Independently calculate ratios for verification.
    calculated_ratios = calculate_ratios(X)

    return {
        "input": X,
        "target": Y,
        "calculated_ratios": calculated_ratios
    }


def prepare_dataset():

    documents = load_valid_data()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    examples = []
    rejected = 0

    for document in documents:

        try:
            example = prepare_example(document)
            examples.append(example)

        except (KeyError, TypeError, ValueError) as error:
            rejected += 1
            print(f"Skipping document: {error}")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

        for example in examples:

            file.write(
                json.dumps(example, ensure_ascii=False) + "\n"
            )

    print("\nDataset preparation completed.")
    print(f"Total documents: {len(documents)}")
    print(f"Prepared examples: {len(examples)}")
    print(f"Rejected examples: {rejected}")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    prepare_dataset()