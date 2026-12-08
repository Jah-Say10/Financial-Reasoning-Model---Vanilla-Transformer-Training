
import torch
import torch.nn as nn

from model.embeddings import RMSNorm
from model.attention import CausalSelfAttention
from model.feedforward import SwiGLU


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.attention_norm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.norm_eps
        )

        self.attention = CausalSelfAttention(
            hidden_size=config.hidden_size,
            num_heads=config.num_heads,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout,
            bias=config.use_bias
        )

        self.ffn_norm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.norm_eps
        )

        self.feedforward = SwiGLU(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            dropout=config.dropout,
            bias=config.use_bias
        )

    def forward(self, x):
        # 1. Pre-normalization + causal self-attention
        x = x + self.attention(self.attention_norm(x))

        # 2. Pre-normalization + SwiGLU feed-forward
        x = x + self.feedforward(self.ffn_norm(x))

        return x
