# python -m tests.test_transformer_block

import torch

from model.config import FinancialTransformerConfig
from model.transformer_block import TransformerBlock


def test_transformer_block():
    config = FinancialTransformerConfig()

    block = TransformerBlock(config)

    # Batch size = 2, sequence length = 128
    x = torch.randn(2, 128, config.hidden_size)

    output = block(x)

    # Check output dimensions
    assert output.shape == x.shape

    # Check backward propagation
    loss = output.mean()
    loss.backward()

    # Check that gradients exist
    for name, param in block.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient: {name}"

    print("Transformer block test passed!")
    print("Input shape:", x.shape)
    print("Output shape:", output.shape)


if __name__ == "__main__":
    test_transformer_block()
