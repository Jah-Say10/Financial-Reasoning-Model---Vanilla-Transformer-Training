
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

MAX_NEW_TOKENS = 300

TEMPERATURE = 0.8

TOP_K = 50

# Stop generation at EOS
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
# LOAD CHECKPOINT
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

print(
    "Training epoch:",
    checkpoint["epoch"]
)

print(
    "Validation loss:",
    checkpoint["validation_loss"]
)

print(
    "Vocabulary:",
    config.vocab_size
)

print(
    "Context length:",
    config.max_seq_len
)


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
# TEXT GENERATION
# ==========================================

@torch.no_grad()
def generate(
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

    # Tokenize prompt
    encoded = tokenizer.encode(
        prompt
    )

    input_ids = torch.tensor(
        [encoded.ids],
        dtype=torch.long,
        device=DEVICE
    )

    if input_ids.shape[1] == 0:
        raise ValueError("Prompt cannot be empty.")

    if input_ids.shape[1] > config.max_seq_len:

        raise ValueError(
            "Prompt exceeds the model context length."
        )

    prompt_length = input_ids.shape[1]

    # ======================================
    # AUTOREGRESSIVE GENERATION
    # ======================================

    for _ in range(max_new_tokens):

        context = input_ids[
            :, -config.max_seq_len:
        ]

        logits = model(context)

        next_token_logits = logits[:, -1, :].clone()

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

        # Append token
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
# FINANCIAL PROMPTS
# ==========================================

PROMPTS = {

    "financial_analysis": """
Analyze the following financial information.

Explain the financial performance, profitability,
liquidity, solvency and operational efficiency.

Use financial terminology and show relevant formulas.

Financial data:

Revenue: 3,000,000 USD
Cost of goods sold: 1,500,000 USD
Operating income: 900,000 USD
Interest expense: 50,000 USD
Net income: 637,500 USD

Balance sheet:

Current assets: 900,000 USD
Current liabilities: 300,000 USD
Total assets: 2,000,000 USD
Total liabilities: 700,000 USD
Shareholders equity: 1,300,000 USD
Cash and equivalents: 300,000 USD
Inventory: 300,000 USD

Financial analysis:
""",

    "financial_ratios": """
Explain how to calculate and interpret the following
financial ratios:

1. Current ratio
2. Quick ratio
3. Debt-to-equity ratio
4. Return on Assets (ROA)
5. Return on Equity (ROE)
6. Net profit margin
7. Gross profit margin

Provide formulas, calculations and interpretations.

Financial analysis:
""",

    "financial_accounting": """
Explain the difference between assets, liabilities,
shareholders equity, revenue and expenses.

Discuss how these elements interact in a company's
balance sheet and income statement.

Financial accounting explanation:
""",

    "financial_forecasting": """
Explain the methodology for preparing a financial
forecast for a manufacturing company.

Discuss revenue projections, operating expenses,
working capital, capital expenditures and cash flow.

Financial forecasting methodology:
"""
}


# ==========================================
# INTERACTIVE INFERENCE
# ==========================================

def interactive_mode():

    print("\n================================")
    print("FINANCIAL LANGUAGE MODEL")
    print("================================")

    print("Enter a financial question.")
    print("Type 'exit' to quit.")

    while True:

        print("\n")

        prompt = input("You: ").strip()

        if prompt.lower() in ["exit", "quit"]:

            print("Goodbye!")
            break

        if not prompt:
            continue

        print("\nGenerating response...\n")

        result = generate(
            prompt=prompt,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_k=TOP_K
        )

        print("Financial Model:")

        print(result)


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    print("\n========== INFERENCE TEST ==========\n")

    prompt = PROMPTS["financial_analysis"]

    result = generate(prompt)

    print("Prompt:")
    print(prompt)

    print("\n========== MODEL OUTPUT ==========\n")

    print(result)

    # Uncomment for interactive questions
    # interactive_mode()