# python -m model.config


from dataclasses import dataclass


@dataclass
class FinancialTransformerConfig:

    # Tokenizer
    vocab_size: int = 12000

    # Transformer architecture
    hidden_size: int = 512
    num_layers: int = 6
    num_heads: int = 8
    intermediate_size: int = 1408

    # Sequence
    max_seq_len: int = 1024

    # Regularization
    dropout: float = 0.1

    # Architecture
    norm_eps: float = 1e-5
    tie_embeddings: bool = True

    # Numerical precision
    use_bias: bool = False

    def validate(self):

        assert self.hidden_size % self.num_heads == 0
        assert self.hidden_size > 0
        assert self.num_layers > 0
        assert self.vocab_size > 0
        assert self.max_seq_len > 0

    @property
    def head_dim(self):
        return self.hidden_size // self.num_heads


if __name__ == "__main__":

    config = FinancialTransformerConfig()
    config.validate()

    print("Financial Transformer Configuration")
    print("-----------------------------------")
    print(f"Vocabulary: {config.vocab_size}")
    print(f"Hidden size: {config.hidden_size}")
    print(f"Layers: {config.num_layers}")
    print(f"Heads: {config.num_heads}")
    print(f"Head dimension: {config.head_dim}")
    print(f"FFN dimension: {config.intermediate_size}")
    print(f"Context length: {config.max_seq_len}")
