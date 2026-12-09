
# python inference.py

import torch

from tokenizers import Tokenizer

from model.config import FinancialTransformerConfig
from model.transformer import FinancialTransformer


# ==========================================
# CONFIGURATION
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT = "checkpoints/pretrain_latest.pt"

TOKENIZER_PATH = (
    "tokenizer/financial_bpe/tokenizer.json"
)

MAX_NEW_TOKENS = 200

TEMPERATURE = 0.8

TOP_K = 50

STOP_ON_EOS = True


# ==========================================
# LOAD TOKENIZER
# ==========================================

tokenizer = Tokenizer.from_file(
    TOKENIZER_PATH
)

PAD_ID = tokenizer.token_to_id("[PAD]")
EOS_ID = tokenizer.token_to_id("[EOS]")
BOS_ID = tokenizer.token_to_id("[BOS]")


# ==========================================
# LOAD MODEL
# ==========================================

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=False
)

config = FinancialTransformerConfig(
    **checkpoint["config"]
)

model = FinancialTransformer(
    config
).to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("\nModel loaded successfully!")

print("Device:", DEVICE)

print(
    "Parameters:",
    f"{model.count_parameters():,}"
)

print("Training epoch:", checkpoint["epoch"])

print(
    "Validation loss:",
    checkpoint["validation_loss"]
)

print("Vocabulary:", config.vocab_size)

print("Context length:", config.max_seq_len)


# ==========================================
# SPECIAL TOKEN FILTERING
# ==========================================

BLOCKED_SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[BOS]",
    "<|company|>",
    "<|financial_statements|>",
    "<|document|>",
    "<|page|>",
    "<|source|>",
    "<|task|>",
    "<|analysis|>",
    "<|end_of_analysis|>",
]


def get_blocked_token_ids():

    blocked_ids = []

    for special in BLOCKED_SPECIAL_TOKENS:

        token_id = tokenizer.token_to_id(
            special
        )

        if token_id is not None:
            blocked_ids.append(token_id)

    return blocked_ids


BLOCKED_TOKEN_IDS = get_blocked_token_ids()


# ==========================================
# TOKENIZATION
# ==========================================

def encode_prompt(prompt):

    if not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    encoded = tokenizer.encode(prompt)

    if not encoded.ids:
        raise ValueError("Prompt produced no tokens.")

    input_ids = torch.tensor(
        [encoded.ids],
        dtype=torch.long,
        device=DEVICE
    )

    if input_ids.shape[1] > config.max_seq_len:

        raise ValueError(
            "Prompt exceeds model context length."
        )

    return input_ids


# ==========================================
# NEXT TOKEN PREDICTION
# ==========================================

@torch.no_grad()
def predict_next_token(
    prompt,
    top_k=10
):

    input_ids = encode_prompt(prompt)

    # Forward pass
    logits = model(input_ids)

    # Get logits for the final position
    next_token_logits = logits[:, -1, :].clone()

    # Block unwanted special tokens
    if BLOCKED_TOKEN_IDS:

        next_token_logits[
            :, BLOCKED_TOKEN_IDS
        ] = float("-inf")

    # Calculate probabilities
    probabilities = torch.softmax(
        next_token_logits,
        dim=-1
    )

    # Get top-k predictions
    k = min(
        top_k,
        probabilities.size(-1)
    )

    top_probs, top_ids = torch.topk(
        probabilities,
        k=k,
        dim=-1
    )

    predictions = []

    for probability, token_id in zip(
        top_probs[0],
        top_ids[0]
    ):

        token_id = token_id.item()

        token_text = tokenizer.decode(
            [token_id]
        )

        predictions.append({

            "token_id": token_id,

            "token": token_text,

            "probability": probability.item()

        })

    return predictions


# ==========================================
# AUTOREGRESSIVE TEXT GENERATION
# ==========================================

@torch.no_grad()
def generate_text(
    prompt,
    max_new_tokens=MAX_NEW_TOKENS,
    temperature=TEMPERATURE,
    top_k=TOP_K
):

    if temperature <= 0:
        raise ValueError(
            "Temperature must be greater than zero."
        )

    if max_new_tokens <= 0:
        raise ValueError(
            "max_new_tokens must be positive."
        )

    input_ids = encode_prompt(prompt)

    prompt_length = input_ids.shape[1]

    # ======================================
    # GENERATION LOOP
    # ======================================

    for _ in range(max_new_tokens):

        # Keep context within model limits
        context = input_ids[
            :, -config.max_seq_len:
        ]

        # Forward pass
        logits = model(context)

        # Final token logits
        next_token_logits = logits[
            :, -1, :
        ].clone()

        # Temperature
        next_token_logits = (
            next_token_logits / temperature
        )

        # Block unwanted special tokens
        if BLOCKED_TOKEN_IDS:

            next_token_logits[
                :, BLOCKED_TOKEN_IDS
            ] = float("-inf")

        # Top-K sampling
        if top_k is not None and top_k > 0:

            k = min(
                top_k,
                next_token_logits.size(-1)
            )

            values, _ = torch.topk(
                next_token_logits,
                k
            )

            threshold = values[:, -1].unsqueeze(-1)

            next_token_logits[
                next_token_logits < threshold
            ] = float("-inf")

        # Probability distribution
        probabilities = torch.softmax(
            next_token_logits,
            dim=-1
        )

        # Sample next token
        next_token = torch.multinomial(
            probabilities,
            num_samples=1
        )

        # Append generated token
        input_ids = torch.cat(
            [input_ids, next_token],
            dim=1
        )

        # Stop on EOS
        if STOP_ON_EOS and EOS_ID is not None:

            if next_token.item() == EOS_ID:
                break

    # ======================================
    # DECODE GENERATED TEXT
    # ======================================

    generated_ids = input_ids[
        0, prompt_length:
    ].tolist()

    generated_text = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    )

    return generated_text


# ==========================================
# MODE 1: TEXT GENERATION
# ==========================================

def text_generation_mode():

    print("\n================================")
    print("PRETRAINED TEXT GENERATION")
    print("================================")

    print("Enter a text prefix.")
    print("The model will continue the text.")
    print("Type 'exit' to return.")

    while True:

        prompt = input("\nText prefix: ").strip()

        if prompt.lower() in ["exit", "quit"]:
            break

        if not prompt:
            continue

        print("\nGenerating...\n")

        result = generate_text(
            prompt=prompt
        )

        print("Generated continuation:")
        print("--------------------------------")

        print(prompt + result)

        print("--------------------------------")


# ==========================================
# MODE 2: NEXT TOKEN PREDICTION
# ==========================================

def next_token_mode():

    print("\n================================")
    print("NEXT TOKEN PREDICTION")
    print("================================")

    print("Enter a text prefix.")
    print("The model will predict the next tokens.")
    print("Type 'exit' to return.")

    while True:

        prompt = input("\nText prefix: ").strip()

        if prompt.lower() in ["exit", "quit"]:
            break

        if not prompt:
            continue

        predictions = predict_next_token(
            prompt=prompt,
            top_k=10
        )

        print("\nTop next-token predictions:")
        print("--------------------------------")

        for index, prediction in enumerate(
            predictions,
            start=1
        ):

            print(
                f"{index:2d}. "
                f"Token: {repr(prediction['token']):20s} "
                f"Probability: "
                f"{prediction['probability'] * 100:.4f}%"
            )

        print("--------------------------------")


# ==========================================
# MAIN MENU
# ==========================================

def main():

    while True:

        print("\n================================")
        print("FINANCIAL TRANSFORMER")
        print("PRETRAINING INFERENCE")
        print("================================")

        print("1. Text Generation")
        print("2. Next Token Prediction")
        print("3. Exit")

        choice = input("\nSelect mode: ").strip()

        if choice == "1":

            text_generation_mode()

        elif choice == "2":

            next_token_mode()

        elif choice == "3":

            print("\nGoodbye!")

            break

        else:

            print("\nInvalid selection.")


if __name__ == "__main__":

    main()
