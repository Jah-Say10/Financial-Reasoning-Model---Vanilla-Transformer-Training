
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.embeddings import (
    RotaryEmbedding,
    apply_rotary_pos_emb
)


class CausalSelfAttention(nn.Module):

    def __init__(
        self,
        hidden_size=512,
        num_heads=8,
        max_seq_len=1024,
        dropout=0.1,
        bias=False
    ):
        super().__init__()

        assert hidden_size % num_heads == 0

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.dropout = dropout

        # Q, K, V projections
        self.qkv_proj = nn.Linear(
            hidden_size,
            3 * hidden_size,
            bias=bias
        )

        # Output projection
        self.out_proj = nn.Linear(
            hidden_size,
            hidden_size,
            bias=bias
        )

        # Rotary positional embeddings
        self.rope = RotaryEmbedding(
            head_dim=self.head_dim,
            max_seq_len=max_seq_len
        )

        self.attention_dropout = dropout

        self.residual_dropout = nn.Dropout(dropout)

    def forward(self, x):

        batch_size, seq_len, _ = x.shape

        # ----------------------------------
        # 1. QKV projection
        # ----------------------------------

        qkv = self.qkv_proj(x)

        qkv = qkv.view(
            batch_size,
            seq_len,
            3,
            self.num_heads,
            self.head_dim
        )

        q, k, v = qkv.unbind(dim=2)

        # [B, H, S, D]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # ----------------------------------
        # 2. Apply RoPE
        # ----------------------------------

        cos, sin = self.rope(seq_len)

        q, k = apply_rotary_pos_emb(
            q, k, cos, sin
        )

        # ----------------------------------
        # 3. Causal self-attention
        # ----------------------------------

        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=(
                self.attention_dropout
                if self.training else 0.0
            ),
            is_causal=True
        )

        # ----------------------------------
        # 4. Merge attention heads
        # ----------------------------------

        output = output.transpose(1, 2).contiguous()

        output = output.view(
            batch_size,
            seq_len,
            self.hidden_size
        )

        # ----------------------------------
        # 5. Output projection
        # ----------------------------------

        output = self.out_proj(output)

        output = self.residual_dropout(output)

        return output