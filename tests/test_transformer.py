# python -m tests.test_transformer

import torch

from model.config import FinancialTransformerConfig
from model.transformer import FinancialTransformer


def test_transformer():
    config = FinancialTransformerConfig()

    model = FinancialTransformer(config)

    # Simulate a batch of tokenized financial examples
    input_ids = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(2, 128)
    )

    # Forward pass
    logits = model(input_ids)

    expected_shape = (
        2,
        128,
        config.vocab_size
    )

    assert logits.shape == expected_shape

    # Verify tied embeddings
    if config.tie_embeddings:
        assert (
            model.lm_head.weight.data_ptr()
            == model.token_embedding.embedding.weight.data_ptr()
        )

    # Backward pass
    targets = torch.randint(
        0,
        config.vocab_size,
        (2, 128)
    )

    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, config.vocab_size),
        targets.reshape(-1)
    )

    loss.backward()

    # Parameter count
    total_params = model.count_parameters()
    trainable_params = model.count_parameters(trainable_only=True)

    print("Transformer test passed!")
    print("Logits shape:", logits.shape)
    print("Loss:", loss.item())
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model size: {total_params / 1_000_000:.2f}M")


if __name__ == "__main__":
    test_transformer()
