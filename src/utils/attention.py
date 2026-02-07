"""
Pure PyTorch dot-product attention implementation.

Used as the attention backend in the baseline and early-stage TE models
before switching to te.DotProductAttention.
"""

import math
from typing import Optional

import torch
import torch.nn as nn


class DotProductAttention(nn.Module):
    """Scaled dot-product attention using pure PyTorch operations.

    Computes multi-head attention with optional masking and dropout.
    This is the baseline attention used before replacing with
    te.DotProductAttention (Step 3 of the optimization workflow).

    Args:
        num_attention_heads: Number of attention heads.
        kv_channels: Dimension per attention head (hidden_size // num_heads).
        attention_dropout: Dropout probability on attention weights.
    """

    def __init__(
        self,
        num_attention_heads: int,
        kv_channels: int,
        attention_dropout: float,
    ) -> None:
        super().__init__()
        self.projection_size = kv_channels * num_attention_heads
        self.hidden_size_per_attention_head = kv_channels
        self.norm_factor = math.sqrt(self.hidden_size_per_attention_head)
        self.dropout = nn.Dropout(attention_dropout)

    def masked_softmax(
        self, inp: torch.Tensor, mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Apply optional mask and softmax."""
        if mask is not None:
            inp.masked_fill_(mask, -10000.0)
        return torch.nn.Softmax(dim=-1)(inp)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute multi-head dot-product attention.

        Args:
            query: Query tensor of shape [seq_len, batch, num_heads, head_dim].
            key: Key tensor of shape [seq_len, batch, num_heads, head_dim].
            value: Value tensor of shape [seq_len, batch, num_heads, head_dim].
            attention_mask: Optional boolean mask to apply before softmax.

        Returns:
            Attention output of shape [seq_len, batch, hidden_size].
        """
        b = query.size(1)
        np_ = query.size(2)
        sq = query.size(0)
        sk = key.size(0)
        hn = value.size(3)

        # Reshape for batched matrix multiply
        query = query.view(sq, b * np_, -1)
        key = key.view(sk, b * np_, -1)

        # Scaled dot-product: (b*np, sq, sk)
        bmm1 = (
            torch.bmm(query.transpose(0, 1), key.transpose(0, 1).transpose(1, 2))
            / self.norm_factor
        )

        # Apply mask and softmax
        attention_scores = bmm1.view(b, np_, sq, sk)
        attention_probs = self.masked_softmax(attention_scores, attention_mask)
        attention_probs = self.dropout(attention_probs)

        # Weighted sum over values
        value = value.view(sk, b * np_, -1)
        attention_probs = attention_probs.view(b * np_, sq, -1)
        context = torch.bmm(attention_probs, value.transpose(0, 1))

        # Reshape back to [seq_len, batch, hidden_size]
        context = context.view(b, np_, sq, hn)
        context = context.permute(2, 0, 1, 3).contiguous()
        context = context.view(sq, b, self.projection_size)

        return context
