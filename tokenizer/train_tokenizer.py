
# python -m tokenizer.train_tokenizer

import json
import random

from pathlib import Path

from tokenizers import Tokenizer, models, decoders
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

PRETRAIN_DIR = ROOT / "data" / "pretrain"

OUTPUT_DIR = ROOT / "tokenizer" / "financial_bpe"

VOCAB_SIZE = 12000
MIN_FREQUENCY = 2

RANDOM_SEED = 42

# Language filtering
ENGLISH_ONLY = True
MIN_LANG_CONFIDENCE = 0.0

# Special tokens
SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[BOS]",
    "[EOS]",

    # Financial document structure
    "<|company|>",
    "<|financial_statements|>",

    # General document metadata
    "<|document|>",
    "<|page|>",
    "<|source|>",

    # Model reasoning / task tokens
    "<|task|>",
    "<|analysis|>",
    "<|end_of_analysis|>",
]


# ==========================================
# DISCOVER DATASET
# ==========================================

def discover_files():

    if not PRETRAIN_DIR.exists():
        raise FileNotFoundError(PRETRAIN_DIR)

    files = sorted(
        PRETRAIN_DIR.glob("*.jsonl")
    )

    if not files:
        raise RuntimeError(
            f"No JSONL files found in {PRETRAIN_DIR}"
        )

    random.Random(RANDOM_SEED).shuffle(files)

    print("Dataset discovered.")
    print("JSONL files:", len(files))

    return files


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

    # English filtering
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
# TRAINING ITERATOR
# ==========================================

def training_iterator(files):
    """
    Stream text from all JSONL files.

    Only the 'text' field is used.
    Metadata is not serialized into training text.
    """

    total_records = 0
    valid_records = 0
    skipped_records = 0

    for file_path in files:

        print(
            f"\nReading: {file_path.name}"
        )

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            for line_number, line in enumerate(file, 1):

                if not line.strip():
                    continue

                total_records += 1

                try:

                    example = json.loads(line)

                    text = extract_text(example)

                    if text is None:

                        skipped_records += 1
                        continue

                    valid_records += 1

                    yield text

                except (
                    json.JSONDecodeError,
                    UnicodeDecodeError,
                    TypeError,
                    ValueError
                ):

                    skipped_records += 1

                    print(
                        f"Skipping {file_path.name}, "
                        f"line {line_number}"
                    )

    print("\nDataset statistics")
    print("------------------------------")

    print("Total records:", total_records)
    print("Valid records:", valid_records)
    print("Skipped records:", skipped_records)

    print("------------------------------")


# ==========================================
# TOKENIZER TRAINING
# ==========================================

def train_tokenizer():

    files = discover_files()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Initialize BPE tokenizer
    tokenizer = Tokenizer(
        models.BPE(
            unk_token="[UNK]"
        )
    )

    # Byte-level pre-tokenization
    tokenizer.pre_tokenizer = ByteLevel(
        add_prefix_space=False
    )

    tokenizer.decoder = decoders.ByteLevel()

    # BPE trainer
    trainer = BpeTrainer(

        vocab_size=VOCAB_SIZE,

        min_frequency=MIN_FREQUENCY,

        special_tokens=SPECIAL_TOKENS,

        initial_alphabet=ByteLevel.alphabet(),

        show_progress=True
    )

    print("\n================================")
    print("FINANCIAL BPE TOKENIZER TRAINING")
    print("================================")

    print("Dataset:", PRETRAIN_DIR)
    print("Files:", len(files))
    print("Vocabulary target:", VOCAB_SIZE)
    print("Minimum frequency:", MIN_FREQUENCY)

    print("\nTraining tokenizer...")

    tokenizer.train_from_iterator(
        training_iterator(files),
        trainer=trainer
    )

    # ======================================
    # SAVE TOKENIZER
    # ======================================

    tokenizer_path = (
        OUTPUT_DIR / "tokenizer.json"
    )

    tokenizer.save(
        str(tokenizer_path)
    )

    tokenizer.model.save(
        str(OUTPUT_DIR)
    )

    print("\n================================")
    print("TOKENIZER TRAINING COMPLETED")
    print("================================")

    print(
        "Vocabulary size:",
        tokenizer.get_vocab_size()
    )

    print(
        "PAD ID:",
        tokenizer.token_to_id("[PAD]")
    )

    print(
        "UNK ID:",
        tokenizer.token_to_id("[UNK]")
    )

    print(
        "BOS ID:",
        tokenizer.token_to_id("[BOS]")
    )

    print(
        "EOS ID:",
        tokenizer.token_to_id("[EOS]")
    )

    print("Output:", OUTPUT_DIR)


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    train_tokenizer()
