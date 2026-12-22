from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 32_000    
    d_model: int = 768          # Embedding Dim width
    max_seq_len: int = 1024
    d_ff: int = 3072
    n_layers: int =12
    dropout: float = 0.1
    qkv_bias: bool = False
    n_heads: int = 12


    @property
    def d_k(self):
        """The width of one head's Query, Key and Value vectors."""
        return self.d_model // self.n_heads
