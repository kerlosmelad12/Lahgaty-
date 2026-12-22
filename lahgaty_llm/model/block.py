import torch.nn as nn

from .attention import MultiHeadAttention
from .feedforward import FeedForward

class TransformerBlock(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.attn = MultiHeadAttention(config)
        self.ffn = FeedForward(config)

        self.ln1 = nn.LayerNorm(config.d_model)
        self.ln2 = nn.LayerNorm(config.d_model)

        self.dropout = nn.Dropout(config.dropout)


    def forward(self, x, kv_cache=None, use_cache=None):
        att_out,cached_out = self.attn(
                self.ln1(x) 
                )

        x= x + self.dropout(att_out)

        ffn_out = self.ffn(self.ln2(x))

        x= x + self.dropout(ffn_out)

        return x , cached_out
 
