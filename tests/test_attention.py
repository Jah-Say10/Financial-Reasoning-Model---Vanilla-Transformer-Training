# python -m tests.test_attention

import torch

from model.attention import CausalSelfAttention


def test_attention():

    batch_size = 2
    seq_len = 128
    hidden_size = 512

    attention = CausalSelfAttention(
        hidden_size=hidden_size,
        num_heads=8,
        max_seq_len=1024,
        dropout=0.1
    )

    x = torch.randn(
        batch_size,
        seq_len,
        hidden_size
    )

    output = attention(x)

    assert output.shape == (
        batch_size,
        seq_len,
        hidden_size
    )

    print("Output shape:", output.shape)

    # Test backward propagation
    loss = output.mean()
    loss.backward()

    assert attention.qkv_proj.weight.grad is not None

    print("Backward propagation: PASS")


def test_causal_attention():

    attention = CausalSelfAttention(
        hidden_size=512,
        num_heads=8,
        dropout=0.0
    )

    attention.eval()

    x1 = torch.randn(1, 10, 512)
    x2 = x1.clone()

    # Modify future tokens
    x2[:, 5:, :] += 100

    with torch.no_grad():

        out1 = attention(x1)
        out2 = attention(x2)

    # Earlier positions must remain unchanged
    assert torch.allclose(
        out1[:, :5, :],
        out2[:, :5, :],
        atol=1e-5
    )

    print("Causal masking: PASS")


if __name__ == "__main__":

    test_attention()
    test_causal_attention()

    print("\nAll attention tests passed!")
