# Load Json file
# python -m src.dataset

import json
from pathlib import Path

DATA_PATH = Path("data/dataset.json")


def load_data(path=DATA_PATH):
    """Load the dataset containing X -> Y documents."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    documents = data.get("documents")

    if not isinstance(documents, list):
        raise ValueError("Expected a 'documents' list in dataset.json")

    return documents


def validate_document(document):
    """Validate an individual X -> Y document."""

    if not isinstance(document, dict):
        return False

    if "input" not in document or "output" not in document:
        return False

    return (
        isinstance(document["input"], dict)
        and isinstance(document["output"], dict)
    )


def load_valid_data(path=DATA_PATH):

    documents = load_data(path)

    valid_documents = [
        doc for doc in documents
        if validate_document(doc)
    ]

    print(f"Total documents: {len(documents)}")
    print(f"Valid documents: {len(valid_documents)}")
    print(f"Rejected documents: {len(documents) - len(valid_documents)}")

    return valid_documents


if __name__ == "__main__":

    documents = load_valid_data()

    if documents:
        print("\nFirst input:")
        print(json.dumps(documents[0]["input"], indent=2))

        print("\nFirst output:")
        print(json.dumps(documents[0]["output"], indent=2))