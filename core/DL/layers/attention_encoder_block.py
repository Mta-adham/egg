from .positional_encoding import PositionalEncoding
import torch
from torch import nn
from torch.nn import MultiheadAttention


class AttnEncoderBlock(nn.Module):
    def __init__(self, L, d_model, num_heads, dropout=0.2):
        super().__init__()
        self.pos_encoder = PositionalEncoding(d_model, max_len=L)
        self.self_attn = MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        # Src: Shape (batch_size, seq_len, d_model)
        # output: Shape (batch_size, seq_len, d_model)
        src = self.pos_encoder(src)
        attn_output, _ = self.self_attn(src, src, src)
        src = self.norm(src + self.dropout(attn_output))
        return src
