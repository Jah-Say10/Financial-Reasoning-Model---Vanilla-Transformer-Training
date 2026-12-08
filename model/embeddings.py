
import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """
    Converts token IDs into dense embedding vectors.
    """

    def __init__(self, vocab_size, hidden_size):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=hidden_size
        )

        self.hidden_size = hidden_size

    def forward(self, input_ids):
        """
        input_ids: [batch_size, seq_len]
        output:    [batch_size, seq_len, hidden_size]
        """

        x = self.embedding(input_ids)

        # Standard Transformer embedding scaling
        x = x * (self.hidden_size ** 0.5)

        return x


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.
    """

    def __init__(self, hidden_size, eps=1e-5):
        super().__init__()

        self.eps = eps

        self.weight = nn.Parameter(
            torch.ones(hidden_size)
        )

    def forward(self, x):

        input_dtype = x.dtype

        # Compute variance in float32 for stability
        x_float = x.float()

        variance = x_float.pow(2).mean(
            dim=-1,
            keepdim=True
        )

        x_norm = x_float * torch.rsqrt(
            variance + self.eps
        )

        return (
            self.weight * x_norm.to(input_dtype)
        )


class RotaryEmbedding(nn.Module):
    """
    Rotary Positional Embeddings (RoPE).

    Produces cosine and sine positional frequencies.
    Applied to query and key tensors inside attention.
    """

    def __init__(
        self,
        head_dim,
        max_seq_len=1024,
        base=10000
    ):
        super().__init__()

        if head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head dimension.")

        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.base = base

        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))

        self.register_buffer(
            "inv_freq",
            inv_freq,
            persistent=False
        )

        self._build_cache()

    def _build_cache(self):

        positions = torch.arange(
            self.max_seq_len,
            dtype=torch.float32,
            device=self.inv_freq.device
        )

        frequencies = torch.outer(
            positions,
            self.inv_freq
        )

        # Duplicate frequencies for even/odd dimensions
        frequencies = torch.cat(
            [frequencies, frequencies],
            dim=-1
        )

        self.register_buffer(
            "cos_cached",
            frequencies.cos(),
            persistent=False
        )

        self.register_buffer(
            "sin_cached",
            frequencies.sin(),
            persistent=False
        )

    def forward(self, seq_len):

        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds "
                f"maximum {self.max_seq_len}"
            )

        cos = self.cos_cached[:seq_len]
        sin = self.sin_cached[:seq_len]

        return cos, sin


def rotate_half(x):
    """
    Rotate the last dimension by swapping
    halves and negating the first half.
    """

    half = x.shape[-1] // 2

    x1 = x[..., :half]
    x2 = x[..., half:]

    return torch.cat(
        [-x2, x1],
        dim=-1
    )


def apply_rotary_pos_emb(q, k, cos, sin):
    """
    Apply RoPE to query and key tensors.

    q, k: [batch, heads, seq_len, head_dim]
    cos, sin: [seq_len, head_dim]
    """

    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)

    q_rotated = (
        q * cos + rotate_half(q) * sin
    )

    k_rotated = (
        k * cos + rotate_half(k) * sin
    )

    return q_rotated, k_rotated
