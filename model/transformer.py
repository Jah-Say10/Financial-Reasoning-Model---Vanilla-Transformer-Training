
import torch
import torch.nn as nn

from model.embeddings import TokenEmbedding, RMSNorm
from model.transformer_block import TransformerBlock


class FinancialTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()

        config.validate()
        self.config = config

        # 1. Token embeddings
        self.token_embedding = TokenEmbedding(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size
        )

        # 2. Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.num_layers)
        ])

        # 3. Final normalization
        self.final_norm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.norm_eps
        )

        # 4. Language model output head
        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False
        )

        # 5. Tie input embeddings and output weights
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.embedding.weight

        self.apply(self._initialize_weights)

    def _initialize_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids):
        """
        Args:
            input_ids: [batch_size, sequence_length]

        Returns:
            logits: [batch_size, sequence_length, vocab_size]
        """

        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape [batch_size, sequence_length]"
            )

        batch_size, seq_len = input_ids.shape

        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds "
                f"maximum {self.config.max_seq_len}"
            )

        # Token embeddings
        x = self.token_embedding(input_ids)

        # Transformer layers
        for block in self.blocks:
            x = block(x)

        # Final normalization
        x = self.final_norm(x)

        # Predict vocabulary logits
        logits = self.lm_head(x)

        return logits

    def count_parameters(self, trainable_only=False):
        parameters = self.parameters()

        if trainable_only:
            parameters = (
                p for p in parameters if p.requires_grad
            )

        return sum(p.numel() for p in parameters)
