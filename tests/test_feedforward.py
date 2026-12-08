# python -m tests.test_feedforward

import torch

from model.feedforward import SwiGLU


def test_forward():

    batch_size = 2
    seq_len = 128
    hidden_size = 512

    model = SwiGLU(
        hidden_size=512,
        intermediate_size=1408,
        dropout=0.1
    )

    x = torch.randn(
        batch_size,
        seq_len,
        hidden_size
    )

    output = model(x)

    assert output.shape == (
        batch_size,
        seq_len,
        hidden_size
    )

    print("Forward pass: PASS")


def test_backward():

    model = SwiGLU(
        hidden_size=512,
        intermediate_size=1408
    )

    x = torch.randn(
        2, 128, 512,
        requires_grad=True
    )

    output = model(x)

    loss = output.mean()

    loss.backward()

    assert x.grad is not None

    assert model.gate_proj.weight.grad is not None
    assert model.up_proj.weight.grad is not None
    assert model.down_proj.weight.grad is not None

    print("Backward propagation: PASS")


def test_parameter_count():

    model = SwiGLU(
        hidden_size=512,
        intermediate_size=1408
    )

    params = sum(
        p.numel() for p in model.parameters()
    )

    expected = (
        3 * 512 * 1408
    )

    assert params == expected

    print("Parameters:", params)
    print("Parameter count: PASS")


if __name__ == "__main__":

    test_forward()
    test_backward()
    test_parameter_count()

    print("\nAll feedforward tests passed!")
