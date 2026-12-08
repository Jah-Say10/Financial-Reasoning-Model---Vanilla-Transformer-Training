
import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    """
    SwiGLU Feedforward Network.

    Formula:
        output = down_proj(
            SiLU(gate_proj(x)) * up_proj(x)
        )
    """

    def __init__(
        self,
        hidden_size=512,
        intermediate_size=1408,
        dropout=0.1,
        bias=False
    ):
        super().__init__()

        self.gate_proj = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=bias
        )

        self.up_proj = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=bias
        )

        self.down_proj = nn.Linear(
            intermediate_size,
            hidden_size,
            bias=bias
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        # Gate branch
        gate = F.silu(self.gate_proj(x))

        # Up branch
        up = self.up_proj(x)

        # Element-wise gating
        hidden = gate * up

        # Project back to hidden dimension
        output = self.down_proj(hidden)

        output = self.dropout(output)

        return output
