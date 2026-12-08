
# python -m tests.evaluate_tokenizer

import json
import random

from pathlib import Path
from collections import Counter

from tokenizers import Tokenizer


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

TOKENIZER_PATH = (ROOT / "tokenizer" / "financial_bpe" / "tokenizer.json")

PRETRAIN_DIR = ROOT / "data" / "pretrain"

RANDOM_SEED = 42

ENGLISH_ONLY = True
MIN_LANG_CONFIDENCE = 0.0

# Limit frequent-token statistics to avoid
# excessive memory consumption.
TOP_K = 30

# Financial terminology
FINANCIAL_TERMS = [
    "EBITDA",
    "ROA",
    "ROE",
    "Liquidity",
    "Solvency",
    "SYSCOHADA",
    "XOF",
    "FCFA",
    "Revenue",
    "Liabilities",
    "Shareholders_equity",
    "Cash_and_equivalents",
    "Depreciation",
    "Amortization",
    "Working Capital",
    "Net Income",
    "Operating Cash Flow",
    "Balance Sheet",
    "Income Statement",
    "Accounts Receivable",
    "Accounts Payable",
    "Current Assets",
    "Total Assets",
    "Gross Profit",
    "EBIT",
]

# Numerical values
NUMBERS = [
    "3000000",
    "637500",
    "21.25%",
    "0.5385",
    "-250000",
    "2025",
    "1,250,000",
    "3.75",
    "10.5%",
    "(500000)",
    "XOF 2500000",
    "FCFA 1500000",
]


# ==========================================
# TOKENIZER
# ==========================================

def load_tokenizer():

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(TOKENIZER_PATH)

    tokenizer = Tokenizer.from_file(
        str(TOKENIZER_PATH)
    )

    print("Tokenizer loaded.")
    print("Vocabulary:", tokenizer.get_vocab_size())

    return tokenizer


# ==========================================
# DISCOVER JSONL FILES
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

    print("\nDataset discovered.")
    print("Total JSONL files:", len(files))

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
# EVALUATE DATASET
# ==========================================

def evaluate_dataset(tokenizer, files):

    total_files = 0

    total_records = 0
    valid_records = 0
    skipped_records = 0

    total_tokens = 0
    total_chars = 0
    total_words = 0

    min_tokens = None
    max_tokens = 0

    token_frequency = Counter()

    print("\nEvaluating tokenizer...")

    for file_path in files:

        total_files += 1

        print(
            f"\n[{total_files}/{len(files)}] "
            f"Processing {file_path.name}"
        )

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            for line in file:

                if not line.strip():
                    continue

                total_records += 1

                try:

                    example = json.loads(line)

                    text = extract_text(example)

                    if text is None:

                        skipped_records += 1
                        continue

                    encoding = tokenizer.encode(text)

                    token_count = len(encoding.ids)

                    if token_count == 0:
                        skipped_records += 1
                        continue

                    word_count = len(text.split())

                    total_tokens += token_count
                    total_chars += len(text)
                    total_words += word_count

                    valid_records += 1

                    min_tokens = (
                        token_count
                        if min_tokens is None
                        else min(min_tokens, token_count)
                    )

                    max_tokens = max(
                        max_tokens,
                        token_count
                    )

                    token_frequency.update(
                        encoding.tokens
                    )

                except (
                    json.JSONDecodeError,
                    UnicodeDecodeError,
                    TypeError,
                    ValueError
                ):

                    skipped_records += 1

    # ======================================
    # CALCULATE METRICS
    # ======================================

    avg_tokens = (
        total_tokens / valid_records
        if valid_records else 0
    )

    avg_words = (
        total_words / valid_records
        if valid_records else 0
    )

    avg_chars = (
        total_chars / valid_records
        if valid_records else 0
    )

    chars_per_token = (
        total_chars / total_tokens
        if total_tokens else 0
    )

    tokens_per_word = (
        total_tokens / total_words
        if total_words else 0
    )

    word_token_ratio = (
        total_words / total_tokens
        if total_tokens else 0
    )

    # ======================================
    # DISPLAY RESULTS
    # ======================================

    print("\n========================================")
    print("FINANCIAL TOKENIZER EVALUATION")
    print("========================================")

    print("\nDATASET STATISTICS")
    print("----------------------------------------")

    print("Files processed:", total_files)

    print("Total records:", total_records)

    print("Valid records:", valid_records)

    print("Skipped records:", skipped_records)

    print("\nTOKEN STATISTICS")
    print("----------------------------------------")

    print("Total tokens:", f"{total_tokens:,}")

    print("Total words:", f"{total_words:,}")

    print("Total characters:", f"{total_chars:,}")

    print("Average tokens/document:", f"{avg_tokens:.2f}")

    print("Average words/document:", f"{avg_words:.2f}")

    print("Average characters/document:", f"{avg_chars:.2f}")

    print("Minimum tokens/document:", min_tokens or 0)

    print("Maximum tokens/document:", max_tokens)

    print("\nTOKENIZATION EFFICIENCY")
    print("----------------------------------------")

    print("Characters per token:", f"{chars_per_token:.4f}")

    print("Tokens per word:", f"{tokens_per_word:.4f}")

    print("Words per token:", f"{word_token_ratio:.4f}")

    print("\nVOCABULARY UTILIZATION")
    print("----------------------------------------")

    vocabulary_size = tokenizer.get_vocab_size()

    unique_tokens = len(token_frequency)

    utilization = (
        unique_tokens / vocabulary_size * 100
        if vocabulary_size else 0
    )

    print("Vocabulary size:", vocabulary_size)

    print("Unique observed tokens:", unique_tokens)

    print("Vocabulary utilization:", f"{utilization:.2f}%")

    print("\nTOP FREQUENT TOKENS")
    print("----------------------------------------")

    for token, count in token_frequency.most_common(TOP_K):

        print(f"{repr(token):35} {count:,}")

    return {
        "files": total_files,
        "records": total_records,
        "valid_records": valid_records,
        "skipped_records": skipped_records,
        "total_tokens": total_tokens,
        "total_words": total_words,
        "total_chars": total_chars,
        "avg_tokens": avg_tokens,
        "chars_per_token": chars_per_token,
        "tokens_per_word": tokens_per_word,
        "unique_tokens": unique_tokens,
        "vocabulary_size": vocabulary_size,
    }


# ==========================================
# FINANCIAL TERMINOLOGY EVALUATION
# ==========================================

def evaluate_financial_terms(tokenizer):

    print("\n========================================")
    print("FINANCIAL TERMINOLOGY")
    print("========================================")

    for term in FINANCIAL_TERMS:

        encoding = tokenizer.encode(term)

        print(
            f"{term:30} "
            f"{encoding.tokens} "
            f"({len(encoding.ids)} tokens)"
        )


# ==========================================
# NUMERICAL EVALUATION
# ==========================================

def evaluate_numbers(tokenizer):

    print("\n========================================")
    print("NUMERICAL TOKENIZATION")
    print("========================================")

    for number in NUMBERS:

        encoding = tokenizer.encode(number)

        print(
            f"{number:25} "
            f"{encoding.tokens} "
            f"({len(encoding.ids)} tokens)"
        )


# ==========================================
# SAVE EVALUATION REPORT
# ==========================================

def save_report(metrics):

    report_path = (
        ROOT / "tokenizer" / "financial_bpe"
        / "evaluation_report.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nEvaluation report saved:")
    print(report_path)


# ==========================================
# MAIN
# ==========================================

def main():

    tokenizer = load_tokenizer()

    files = discover_files()

    metrics = evaluate_dataset(
        tokenizer,
        files
    )

    evaluate_financial_terms(tokenizer)

    evaluate_numbers(tokenizer)

    save_report(metrics)

    print("\nEvaluation completed!")


if __name__ == "__main__":

    main()
