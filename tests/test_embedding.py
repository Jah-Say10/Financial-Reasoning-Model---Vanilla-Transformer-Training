
import torch

from model.embeddings import (
    TokenEmbedding,
    RMSNorm,
    RotaryEmbedding,
    rotate_half,
    apply_rotary_pos_emb,
)


# =====================================
# 1. TokenEmbedding
# =====================================

def test_token_embedding():

    model = TokenEmbedding(
        vocab_size=5,
        hidden_size=2
    )

    # Set embedding weights manually
    with torch.no_grad():
        model.embedding.weight.copy_(
            torch.tensor([
                [1.0, 2.0],
                [3.0, 4.0],
                [5.0, 6.0],
                [7.0, 8.0],
                [9.0, 10.0]
            ])
        )

    input_ids = torch.tensor([[0, 2, 4]])

    output = model(input_ids)

    expected = torch.tensor([[
        [1.4142, 2.8284],
        [7.0711, 8.4853],
        [12.7279, 14.1421]
    ]])

    print("TokenEmbedding output:")
    print(output)

    assert torch.allclose(output, expected, atol=1e-3)

    print("TokenEmbedding: PASS\n")


# =====================================
# 2. RMSNorm
# =====================================

def test_rms_norm():

    model = RMSNorm(hidden_size=2, eps=1e-5)

    x = torch.tensor([
        [3.0, 4.0]
    ])

    output = model(x)

    # RMS = sqrt((3² + 4²) / 2)
    # RMS = sqrt(12.5)

    expected = torch.tensor([
        [0.8485, 1.1314]
    ])

    print("RMSNorm output:")
    print(output)

    assert torch.allclose(output, expected, atol=1e-3)

    print("RMSNorm: PASS\n")


# =====================================
# 3. RotaryEmbedding
# =====================================

def test_rotary_embedding():

    rope = RotaryEmbedding(
        head_dim=4,
        max_seq_len=3,
        base=10000
    )

    cos, sin = rope(seq_len=3)

    print("RoPE cosine:")
    print(cos)

    print("RoPE sine:")
    print(sin)

    # At position zero, cos = 1 and sin = 0
    expected_cos = torch.ones(4)
    expected_sin = torch.zeros(4)

    assert torch.allclose(cos[0], expected_cos)
    assert torch.allclose(sin[0], expected_sin)

    print("RotaryEmbedding: PASS\n")


# =====================================
# 4. rotate_half
# =====================================

def test_rotate_half():

    x = torch.tensor([
        [1.0, 2.0, 3.0, 4.0]
    ])

    output = rotate_half(x)

    expected = torch.tensor([
        [-3.0, -4.0, 1.0, 2.0]
    ])

    print("rotate_half output:")
    print(output)

    assert torch.equal(output, expected)

    print("rotate_half: PASS\n")


# =====================================
# 5. apply_rotary_pos_emb
# =====================================

def test_apply_rotary_pos_emb():

    q = torch.tensor([
        [
            [
                [1.0, 2.0, 3.0, 4.0]
            ]
        ]
    ])

    k = torch.tensor([
        [
            [
                [5.0, 6.0, 7.0, 8.0]
            ]
        ]
    ])

    # Position zero: cos = 1, sin = 0
    cos = torch.ones(1, 4)
    sin = torch.zeros(1, 4)

    q_out, k_out = apply_rotary_pos_emb(
        q, k, cos, sin
    )

    print("Query output:")
    print(q_out)

    print("Key output:")
    print(k_out)

    assert torch.equal(q_out, q)
    assert torch.equal(k_out, k)

    print("apply_rotary_pos_emb: PASS\n")


# =====================================
# Run all tests
# =====================================

if __name__ == "__main__":

    test_token_embedding()
    test_rms_norm()
    test_rotary_embedding()
    test_rotate_half()
    test_apply_rotary_pos_emb()

    print("All tests passed!")
