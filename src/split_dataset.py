# python -m src.split_dataset

import json
import random
from pathlib import Path
from collections import defaultdict

INPUT_PATH = Path("data/processed/training_dataset.jsonl")
OUTPUT_DIR = Path("data/splits")

TRAIN_RATIO = 0.80
VALIDATION_RATIO = 0.10
TEST_RATIO = 0.10

SEED = 42

def load_dataset():

    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def get_company(example):

    company = example["input"].get("company", {})

    if isinstance(company, dict):
        return company.get("name", "UNKNOWN")

    return str(company)


def split_by_company(examples):

    groups = defaultdict(list)

    for example in examples:
        company = get_company(example)
        groups[company].append(example)

    companies = list(groups.keys())

    random.Random(SEED).shuffle(companies)

    total = len(companies)

    train_end = int(total * TRAIN_RATIO)
    validation_end = train_end + int(total * VALIDATION_RATIO)

    train_companies = companies[:train_end]
    validation_companies = companies[train_end:validation_end]
    test_companies = companies[validation_end:]

    train = [
        ex for company in train_companies
        for ex in groups[company]
    ]

    validation = [
        ex for company in validation_companies
        for ex in groups[company]
    ]

    test = [
        ex for company in test_companies
        for ex in groups[company]
    ]

    return train, validation, test


def save_split(data, filename):

    path = OUTPUT_DIR / filename

    with open(path, "w", encoding="utf-8") as file:

        for example in data:
            file.write(
                json.dumps(example, ensure_ascii=False) + "\n"
            )

    print(f"{filename}: {len(data)} examples")


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    examples = load_dataset()

    train, validation, test = split_by_company(examples)

    save_split(train, "train.jsonl")
    save_split(validation, "validation.jsonl")
    save_split(test, "test.jsonl")

    print("\nDataset splitting completed.")

    print(f"Total: {len(examples)}")
    print(f"Training: {len(train)}")
    print(f"Validation: {len(validation)}")
    print(f"Testing: {len(test)}")

    # Check company leakage.
    train_companies = {get_company(x) for x in train}
    val_companies = {get_company(x) for x in validation}
    test_companies = {get_company(x) for x in test}

    assert not train_companies & val_companies
    assert not train_companies & test_companies
    assert not val_companies & test_companies

    print("Company leakage check: PASSED")


if __name__ == "__main__":
    main()
