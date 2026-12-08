# python -m src.validate_dataset

import json
import math
from pathlib import Path
from collections import Counter

from src.dataset import load_valid_data
from src.ratios import calculate_ratios


DATA_PATH = Path("data/processed/training_dataset.jsonl")

# Numerical tolerance
TOLERANCE = 0.01


def load_processed_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    with open(DATA_PATH, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def check_structure(examples):

    errors = []

    for i, example in enumerate(examples):

        for key in ["input", "target", "calculated_ratios"]:

            if key not in example:
                errors.append(f"Example {i}: Missing {key}")

    return errors


def check_missing_values(examples):

    missing = []

    for i, example in enumerate(examples):

        statements = example["input"].get(
            "financial_statements", {}
        )

        for statement_name in [
            "balance_sheet",
            "income_statement",
            "cash_flow_statement"
        ]:

            statement = statements.get(statement_name)

            if not isinstance(statement, dict):
                missing.append(
                    f"Example {i}: Missing {statement_name}"
                )

    return missing


def extract_ratios(data):
    """Extract ratio results from a nested financial analysis."""

    ratios = {}

    analysis = data.get("financial_analysis", {})

    for category, values in analysis.items():

        if not isinstance(values, list):
            continue

        for ratio in values:

            if not isinstance(ratio, dict):
                continue

            name = ratio.get("ratio_name")
            result = ratio.get("result")

            if name is not None and result is not None:
                ratios[name] = result

    return ratios


def check_numerical_accuracy(examples):

    mismatches = []

    for i, example in enumerate(examples):

        expected = extract_ratios(example["target"])

        calculated = {
            ratio["ratio_name"]: ratio["result"]
            for category in example["calculated_ratios"].values()
            for ratio in category
        }

        for name, expected_value in expected.items():

            if name not in calculated:
                mismatches.append(
                    f"Example {i}: {name} not independently calculated"
                )
                continue

            actual = calculated[name]

            if not math.isclose(
                float(expected_value),
                float(actual),
                rel_tol=TOLERANCE,
                abs_tol=TOLERANCE
            ):
                mismatches.append(
                    f"Example {i}: {name}: "
                    f"expected={expected_value}, calculated={actual}"
                )

    return mismatches


def check_duplicates(examples):

    seen = set()
    duplicates = []

    for i, example in enumerate(examples):

        signature = json.dumps(
            {
                "input": example["input"],
                "target": example["target"]
            },
            sort_keys=True
        )

        if signature in seen:
            duplicates.append(f"Example {i}: Duplicate document")

        seen.add(signature)

    return duplicates


def dataset_statistics(examples):

    categories = Counter()
    total_ratios = 0

    for example in examples:

        analysis = example["target"].get(
            "financial_analysis", {}
        )

        for category, values in analysis.items():

            if isinstance(values, list):
                categories[category] += len(values)
                total_ratios += len(values)

    return {
        "total_examples": len(examples),
        "total_ratios": total_ratios,
        "ratios_by_category": dict(categories)
    }


def validate_dataset():

    examples = load_processed_data()

    print("\n========== DATASET VALIDATION ==========")

    checks = {
        "Structure": check_structure(examples),
        "Missing statements": check_missing_values(examples),
        "Numerical accuracy": check_numerical_accuracy(examples),
        "Duplicates": check_duplicates(examples)
    }

    all_passed = True

    for name, errors in checks.items():

        status = "PASS" if not errors else "FAIL"

        print(f"\n[{status}] {name}")

        if errors:
            all_passed = False

            for error in errors[:10]:
                print("  -", error)

            if len(errors) > 10:
                print(f"  ... and {len(errors) - 10} more")

    print("\n========== DATASET STATISTICS ==========")

    stats = dataset_statistics(examples)

    print(json.dumps(stats, indent=2))

    print("\n========== FINAL RESULT ==========")

    print("VALIDATION PASSED" if all_passed else "VALIDATION FAILED")


if __name__ == "__main__":
    validate_dataset()
