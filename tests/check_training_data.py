
# python -m tests.check_training_data

import json
import random

from pathlib import Path

import torch

from torch.utils.data import IterableDataset, DataLoader

from tokenizers import Tokenizer


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

PRETRAIN_DIR = ROOT / "data" / "pretrain"

TOKENIZER_FILE = (
    ROOT / "tokenizer" / "financial_bpe" / "tokenizer.json"
)

BATCH_SIZE = 2

MAX_SEQ_LEN = 1024

NUM_WORKERS = 0

RANDOM_SEED = 42

ENGLISH_ONLY = True
MIN_LANG_CONFIDENCE = 0.0

NUM_BATCHES_TO_CHECK = 3
NUM_DOCUMENTS_TO_DISPLAY = 3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# TOKENIZER
# ==========================================

if not TOKENIZER_FILE.exists():
    raise FileNotFoundError(TOKENIZER_FILE)

tokenizer = Tokenizer.from_file(
    str(TOKENIZER_FILE)
)

EOS_ID = tokenizer.token_to_id("[EOS]")

if EOS_ID is None:
    raise ValueError("[EOS] token not found.")

VOCAB_SIZE = tokenizer.get_vocab_size()

print("\nTokenizer loaded.")
print("Vocabulary size:", VOCAB_SIZE)
print("EOS ID:", EOS_ID)


# ==========================================
# DISCOVER FILES
# ==========================================

if not PRETRAIN_DIR.exists():
    raise FileNotFoundError(PRETRAIN_DIR)

ALL_FILES = sorted(
    PRETRAIN_DIR.glob("*.jsonl")
)

if not ALL_FILES:
    raise RuntimeError(
        "No JSONL files found."
    )

random.Random(RANDOM_SEED).shuffle(
    ALL_FILES
)

# Same deterministic file split as pretraining
validation_count = max(
    1,
    int(len(ALL_FILES) * 0.05)
)

TRAIN_FILES = ALL_FILES[validation_count:]

print("\nDataset discovered.")
print("Total files:", len(ALL_FILES))
print("Training files:", len(TRAIN_FILES))


# ==========================================
# TEXT EXTRACTION
# ==========================================

def extract_text(example):

    if not isinstance(example, dict):
        return None

    text = example.get("text")

    if not isinstance(text, str):
        return None

    text = text.strip()

    if not text:
        return None

    if ENGLISH_ONLY:

        lang = example.get("lang")

        if lang is not None and lang != "en":
            return None

        confidence = example.get(
            "lang_confidence"
        )

        if confidence is not None:

            try:

                if float(confidence) < MIN_LANG_CONFIDENCE:
                    return None

            except (ValueError, TypeError):
                return None

    return text


# ==========================================
# STREAMING DATASET
# ==========================================

class FinancialDataset(IterableDataset):

    def __init__(
        self,
        files,
        tokenizer,
        max_seq_len
    ):

        super().__init__()

        self.files = list(files)
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    def __iter__(self):

        token_buffer = []

        for file_path in self.files:

            with open(
                file_path,
                "r",
                encoding="utf-8"
            ) as file:

                for line in file:

                    if not line.strip():
                        continue

                    try:

                        example = json.loads(line)

                        text = extract_text(example)

                        if text is None:
                            continue

                        token_ids = self.tokenizer.encode(
                            text
                        ).ids

                        if not token_ids:
                            continue

                        # Add EOS between documents
                        token_buffer.extend(token_ids)
                        token_buffer.append(EOS_ID)

                        # Pack into fixed-length sequences
                        while len(token_buffer) >= (
                            self.max_seq_len + 1
                        ):

                            sequence = token_buffer[
                                :self.max_seq_len + 1
                            ]

                            token_buffer = token_buffer[
                                self.max_seq_len:
                            ]

                            yield torch.tensor(
                                sequence,
                                dtype=torch.long
                            )

                    except (
                        json.JSONDecodeError,
                        UnicodeDecodeError,
                        TypeError,
                        ValueError
                    ):

                        continue


# ==========================================
# DATALOADER
# ==========================================

def create_dataloader(files):

    dataset = FinancialDataset(
        files=files,
        tokenizer=tokenizer,
        max_seq_len=MAX_SEQ_LEN
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda"
    )


# ==========================================
# DISPLAY RAW DOCUMENT EXAMPLES
# ==========================================

def inspect_documents(files):

    print("\n================================")
    print("RAW DOCUMENT EXAMPLES")
    print("================================")

    displayed = 0

    for file_path in files:

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            for line in file:

                if not line.strip():
                    continue

                try:

                    example = json.loads(line)

                    text = extract_text(example)

                    if text is None:
                        continue

                    print("\nFile:", file_path.name)

                    print("Source:", example.get("source"))

                    print("Page:", example.get("page"))

                    print("Words:", example.get("n_words"))

                    print("\nText preview:")
                    print(text[:500])

                    print("\nToken preview:")

                    encoding = tokenizer.encode(text)

                    print(
                        encoding.tokens[:40]
                    )

                    print(
                        "Token count:",
                        len(encoding.ids)
                    )

                    displayed += 1

                    if displayed >= NUM_DOCUMENTS_TO_DISPLAY:
                        return

                except (
                    json.JSONDecodeError,
                    TypeError,
                    ValueError
                ):

                    continue


# ==========================================
# INSPECT TRAINING BATCHES
# ==========================================

def inspect_batches():

    print("\n================================")
    print("TRAINING BATCH INSPECTION")
    print("================================")

    train_loader = create_dataloader(
        TRAIN_FILES
    )

    for batch_idx, batch in enumerate(train_loader):

        # Input and next-token labels
        X = batch[:, :-1]
        y = batch[:, 1:]

        print(f"\nBATCH {batch_idx + 1}")
        print("--------------------------------")

        print("Batch shape:", batch.shape)

        print("Input shape:", X.shape)

        print("Label shape:", y.shape)

        print("Input dtype:", X.dtype)

        print("Label dtype:", y.dtype)

        print("Minimum token ID:", batch.min().item())

        print("Maximum token ID:", batch.max().item())

        # Validate sequence dimensions
        assert batch.shape[1] == MAX_SEQ_LEN + 1

        assert X.shape == (
            BATCH_SIZE,
            MAX_SEQ_LEN
        )

        assert y.shape == (
            BATCH_SIZE,
            MAX_SEQ_LEN
        )

        # Validate vocabulary boundaries
        assert batch.min().item() >= 0

        assert batch.max().item() < VOCAB_SIZE

        # Display first sequence
        first_sequence = batch[0].tolist()

        print("\nDecoded input preview:")

        print(
            tokenizer.decode(
                first_sequence[:80]
            )
        )

        print("\nDecoded target preview:")

        print(
            tokenizer.decode(
                first_sequence[1:81]
            )
        )

        # Verify next-token alignment
        assert torch.equal(
            X[:, 1:],
            y[:, :-1]
        )

        print("\nNext-token alignment: PASSED")

        if batch_idx + 1 >= NUM_BATCHES_TO_CHECK:
            break

    else:

        if batch_idx == 0:
            raise RuntimeError(
                "No training batches were generated."
            )

    print("\nBatch inspection completed.")


# ==========================================
# MAIN
# ==========================================

def main():

    inspect_documents(TRAIN_FILES)

    inspect_batches()

    print("\n================================")
    print("DATA VERIFICATION COMPLETED")
    print("================================")


if __name__ == "__main__":

    main()
