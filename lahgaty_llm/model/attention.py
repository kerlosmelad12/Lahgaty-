import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):

    def __init__(self,config):
        super().__init__()
        self.n_heads=config.n_heads
        self.d_k=config.d_k 

        self.w_q = nn.Linear(config.d_model,config.d_model,bias=config.qkv_bias)
        self.w_k = nn.Linear(config.d_model,config.d_model,bias=config.qkv_bias)
        self.w_v = nn.Linear(config.d_model,config.d_model,bias=config.qkv_bias)
        self.W_o = nn.Linear(config.d_model,config.d_model)

        mask = torch.tril(
            torch.ones(config.max_seq_len, config.max_seq_len, dtype=torch.bool)
        )

        self.register_buffer("mask", mask, persistent=False)


    def forward(self,x):

        batch_size,seq_lenght,d_model=x.shape

        q = self.w_q(x).view(batch_size,seq_lenght,self.n_heads,self.d_k).transpose(1, 2) # -> (B,n_heads,seq_lenght,d_k)
        k = self.w_k(x).view(batch_size,seq_lenght,self.n_heads,self.d_k).transpose(1, 2)
        v = self.w_v(x).view(batch_size,seq_lenght,self.n_heads,self.d_k).transpose(1, 2)


        scores = q @ k.transpose(-2, -1)
        scores = scores / self.d_k**0.5

        causal = self.mask[:seq_lenght, :seq_lenght]
        scores = scores.masked_fill(~causal, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        out = weights @ v

        out = out.transpose(1, 2).contiguous().view(batch_size, seq_lenght, d_model)

        return self.W_o(out), weights




