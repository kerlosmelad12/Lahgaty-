import torch
import torch.nn as nn

class InputEmbedding(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.max_seq_lenght=config.max_seq_lenght
        self.dropout = nn.Dropout(config.dropout)
        self.token_embedding = nn.Embedding(
            config.vocab_size, config.d_model
        )
        self.posional_embedding = nn.Embedding(
            config.max_seq_len, config.d_model
        )

    def forward(self, input_ids, position_offset: int=0):

        _,seq_lenght=input_ids.shape

        if seq_lenght + position_offset > self.max_seq_lenght:
            raise ValueError (
                f"sequence length {position_offset + seq_lenght} exceeds "
                f"max_seq_len={self.max_seq_len}"
            )

        positions = torch.arange(
                    position_offset, position_offset + seq_lenght, device=input_ids.device
                )

        token=self.token_embedding(input_ids)
        pos = self.posional_embedding(positions)

        return (self.dropout(token+pos)) #(B, seq_length, d_model)

     