
# python -m training.pretrain

import json
import math
import random
from pathlib import Path

import torch
import torch.nn as nn

from torch.utils.data import IterableDataset, DataLoader
from torch.optim import AdamW

from tokenizers import Tokenizer
from tqdm import tqdm

from model.config import FinancialTransformerConfig
from model.transformer import FinancialTransformer


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

PRETRAIN_DIR = ROOT / "data" / "pretrain"

TOKENIZER_FILE = (ROOT / "tokenizer" / "financial_bpe" / "tokenizer.json")

CHECKPOINT_DIR = ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 2
GRAD_ACCUMULATION = 8

EPOCHS = 1

LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.1

MAX_SEQ_LEN = 1024
WARMUP_STEPS = 100

GRAD_CLIP = 1.0

NUM_WORKERS = 0

# Deterministic file-level split
VALIDATION_RATIO = 0.05
RANDOM_SEED = 42

# Dataset filtering
ENGLISH_ONLY = True
MIN_LANG_CONFIDENCE = 0.0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_AMP = DEVICE.type == "cuda"


# ==========================================
# REPRODUCIBILITY
# ==========================================

random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# ==========================================
# TOKENIZER
# ==========================================

if not TOKENIZER_FILE.exists():
    raise FileNotFoundError(TOKENIZER_FILE)

tokenizer = Tokenizer.from_file(
    str(TOKENIZER_FILE)
)

VOCAB_SIZE = tokenizer.get_vocab_size()

EOS_ID = tokenizer.token_to_id("[EOS]")

if EOS_ID is None:
    print(
        "WARNING: [EOS] token not found. "
        "Using newline separators between documents."
    )
    SEPARATOR_IDS = tokenizer.encode("\n").ids
else:
    SEPARATOR_IDS = [EOS_ID]

print("Tokenizer loaded.")
print("Vocabulary size:", VOCAB_SIZE)


# ==========================================
# DISCOVER JSONL FILES
# ==========================================

if not PRETRAIN_DIR.exists():
    raise FileNotFoundError(PRETRAIN_DIR)

ALL_FILES = sorted(
    PRETRAIN_DIR.glob("*.jsonl")
)

if not ALL_FILES:
    raise RuntimeError(
        f"No JSONL files found in {PRETRAIN_DIR}"
    )

# Deterministic shuffle before splitting
random.Random(RANDOM_SEED).shuffle(ALL_FILES)

validation_count = max(
    1,
    int(len(ALL_FILES) * VALIDATION_RATIO)
)

VAL_FILES = ALL_FILES[:validation_count]

TRAIN_FILES = ALL_FILES[validation_count:]

if not TRAIN_FILES:
    raise RuntimeError("No training files available.")

print("\nDataset discovered.")
print("Total files:", len(ALL_FILES))
print("Training files:", len(TRAIN_FILES))
print("Validation files:", len(VAL_FILES))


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

    # Optional English filtering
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

                        # Separate documents
                        token_buffer.extend(token_ids)
                        token_buffer.extend(SEPARATOR_IDS)

                        # Pack into fixed-length sequences.
                        # Each sequence contains:
                        # MAX_SEQ_LEN inputs + 1 target.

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

        # Remaining incomplete tokens are discarded.
        # They are insufficient for a complete sequence.


# ==========================================
# DATA LOADERS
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
        pin_memory=USE_AMP
    )


# ==========================================
# MODEL CONFIGURATION
# ==========================================

config = FinancialTransformerConfig()

config.vocab_size = VOCAB_SIZE
config.max_seq_len = MAX_SEQ_LEN

config.validate()


# ==========================================
# MODEL
# ==========================================

model = FinancialTransformer(
    config
).to(DEVICE)

LATEST_CHECKPOINT = (CHECKPOINT_DIR / "pretrain_latest.pt")

BEST_CHECKPOINT = (CHECKPOINT_DIR / "pretrain_best.pt")

start_epoch = 0
global_step = 0

best_val_loss = float("inf")

checkpoint = None

# Prefer the latest checkpoint for resuming.
# Fall back to the best checkpoint if necessary.

resume_path = None

if LATEST_CHECKPOINT.exists():

    resume_path = LATEST_CHECKPOINT

elif BEST_CHECKPOINT.exists():

    resume_path = BEST_CHECKPOINT


if resume_path is not None:

    print("\nLoading checkpoint:", resume_path)

    checkpoint = torch.load(
        resume_path,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    start_epoch = checkpoint.get(
        "epoch",
        0
    )

    global_step = checkpoint.get(
        "global_step",
        0
    )

    best_val_loss = checkpoint.get(
        "validation_loss",
        float("inf")
    )

    print("Checkpoint restored.")

else:

    print("\nInitializing a new FinancialTransformer.")


print("\nDevice:", DEVICE)

print(
    "Parameters:",
    f"{model.count_parameters():,}"
)

print("Vocabulary:", config.vocab_size)


# ==========================================
# OPTIMIZER
# ==========================================

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    betas=(0.9, 0.95),
    eps=1e-8
)


# ==========================================
# MIXED PRECISION
# ==========================================

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=USE_AMP
)


# ==========================================
# RESTORE OPTIMIZER AND SCALER
# ==========================================

if checkpoint is not None:

    if "optimizer_state_dict" in checkpoint:

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

    if "scaler_state_dict" in checkpoint:

        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

    print("Optimizer and scaler restored.")


# ==========================================
# LEARNING RATE SCHEDULER
# ==========================================

def get_lr(step, total_steps):

    if step < WARMUP_STEPS:

        return LEARNING_RATE * (
            step + 1
        ) / WARMUP_STEPS

    progress = (
        step - WARMUP_STEPS
    ) / max(
        1,
        total_steps - WARMUP_STEPS
    )

    progress = min(
        max(progress, 0.0),
        1.0
    )

    return LEARNING_RATE * 0.5 * (
        1 + math.cos(math.pi * progress)
    )


# ==========================================
# FORWARD + CAUSAL LANGUAGE MODEL LOSS
# ==========================================

def calculate_loss(input_ids):

    input_ids = input_ids.to(
        DEVICE,
        non_blocking=True
    )

    # Next-token prediction

    inputs = input_ids[:, :-1]
    labels = input_ids[:, 1:]

    with torch.autocast(
        device_type=DEVICE.type,
        dtype=torch.float16,
        enabled=USE_AMP
    ):

        logits = model(inputs)

        loss = nn.functional.cross_entropy(
            logits.reshape(
                -1,
                config.vocab_size
            ),
            labels.reshape(-1)
        )

    return loss


# ==========================================
# VALIDATION
# ==========================================

@torch.no_grad()
def evaluate():

    model.eval()

    val_loader = create_dataloader(
        VAL_FILES
    )

    total_loss = 0.0
    total_batches = 0

    for batch in tqdm(
        val_loader,
        desc="Validation",
        leave=False
    ):

        loss = calculate_loss(batch)

        total_loss += loss.item()
        total_batches += 1

    model.train()

    if total_batches == 0:

        raise RuntimeError(
            "Validation dataset produced no batches."
        )

    return total_loss / total_batches


# ==========================================
# CHECKPOINT SAVING
# ==========================================

def save_checkpoint(
    epoch,
    global_step,
    val_loss,
    best=False
):

    checkpoint_data = {

        "epoch": epoch,

        "global_step": global_step,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "scaler_state_dict":
            scaler.state_dict(),

        "validation_loss": val_loss,

        "config": config.__dict__,

        "vocab_size": VOCAB_SIZE,

        "max_seq_len": MAX_SEQ_LEN,

        "random_seed": RANDOM_SEED
    }

    torch.save(
        checkpoint_data,
        LATEST_CHECKPOINT
    )

    if best:

        torch.save(
            checkpoint_data,
            BEST_CHECKPOINT
        )


# ==========================================
# TRAINING
# ==========================================

def train():

    global start_epoch
    global global_step
    global best_val_loss

    if start_epoch >= EPOCHS:

        print(
            "Training already reached the configured "
            "number of epochs."
        )
        return

    # Count batches once to calculate the LR schedule.
    # This also performs an initial dataset/tokenization pass.

    print("\nCounting training batches...")

    train_loader = create_dataloader(
        TRAIN_FILES
    )

    total_batches = sum(
        1 for _ in train_loader
    )

    if total_batches == 0:

        raise RuntimeError(
            "Training dataset produced no batches."
        )

    steps_per_epoch = math.ceil(
        total_batches / GRAD_ACCUMULATION
    )

    total_steps = steps_per_epoch * EPOCHS

    remaining_steps = (
        steps_per_epoch * (EPOCHS - start_epoch)
    )

    print("\nDataset statistics")
    print("------------------------------")

    print("Training files:", len(TRAIN_FILES))
    print("Validation files:", len(VAL_FILES))

    print("Training batches:", total_batches)

    print("Sequences per batch:", BATCH_SIZE)

    print("Tokens per sequence:", MAX_SEQ_LEN + 1)

    print("Optimizer steps per epoch:", steps_per_epoch)

    print("Remaining optimizer steps:", remaining_steps)

    print("------------------------------")

    print("\nStarting financial pretraining...")

    model.train()

    for epoch in range(start_epoch, EPOCHS):

        train_loader = create_dataloader(
            TRAIN_FILES
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        epoch_loss = 0.0
        batches = 0

        progress = tqdm(
            train_loader,
            total=total_batches,
            desc=f"Epoch {epoch + 1}/{EPOCHS}"
        )

        for batch_idx, batch in enumerate(progress):

            loss = calculate_loss(batch)

            # Correctly handle incomplete final
            # gradient accumulation groups.

            group_start = (
                batch_idx // GRAD_ACCUMULATION
            ) * GRAD_ACCUMULATION

            group_size = min(
                GRAD_ACCUMULATION,
                total_batches - group_start
            )

            scaled_loss = loss / group_size

            scaler.scale(
                scaled_loss
            ).backward()

            epoch_loss += loss.item()
            batches += 1

            should_update = (
                (batch_idx + 1) % GRAD_ACCUMULATION == 0
                or (batch_idx + 1) == total_batches
            )

            if should_update:

                scaler.unscale_(
                    optimizer
                )

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    GRAD_CLIP
                )

                lr = get_lr(
                    global_step,
                    total_steps
                )

                for group in optimizer.param_groups:

                    group["lr"] = lr

                scaler.step(optimizer)
                scaler.update()

                optimizer.zero_grad(
                    set_to_none=True
                )

                global_step += 1

            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}"
            )

        # ======================================
        # EPOCH RESULTS
        # ======================================

        train_loss = epoch_loss / max(
            1,
            batches
        )

        val_loss = evaluate()

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        print(
            f"Training loss:   {train_loss:.4f}"
        )

        print(
            f"Validation loss: {val_loss:.4f}"
        )

        # ======================================
        # BEST CHECKPOINT
        # ======================================

        is_best = val_loss < best_val_loss

        if is_best:

            best_val_loss = val_loss

        save_checkpoint(
            epoch=epoch + 1,
            global_step=global_step,
            val_loss=val_loss,
            best=is_best
        )

        print("\nCheckpoint saved.")

        if is_best:

            print("New best checkpoint!")

        print(
            "Best validation loss:",
            f"{best_val_loss:.4f}"
        )

    print("\nPretraining completed!")

    print(
        "Best validation loss:",
        best_val_loss
    )


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    train()
