"""
Step 5: Fused TE modules for maximum kernel efficiency.

Replaces separate LayerNorm + Linear and LayerNorm + MLP with fused
equivalents: te.LayerNormLinear and te.LayerNormMLP. These fused modules
reduce kernel launch overhead and memory traffic by combining multiple
operations into single GPU kernels.
"""

from typing import Optional

import torch
import torch.nn as nn
import transformer_engine.pytorch as te


class TEFusedTransformerLayer(nn.Module):
    """Transformer layer using fused TE modules for best performance.

    Uses te.LayerNormLinear (fuses LayerNorm + QKV projection) and
    te.LayerNormMLP (fuses LayerNorm + two-layer MLP). Combined with
    te.DotProductAttention for optimized attention.

    Args:
        hidden_size: Model dimension.
        ffn_hidden_size: MLP intermediate dimension.
        num_attention_heads: Number of attention heads.
        layernorm_eps: Epsilon for LayerNorm.
        attention_dropout: Dropout probability on attention weights.
        hidden_dropout: Dropout probability on sub-layer outputs.
    """

    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        num_attention_heads: int,
        layernorm_eps: float = 1e-5,
        attention_dropout: float = 0.1,
        hidden_dropout: float = 0.1,
    ):
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.kv_channels = hidden_size // num_attention_heads

        # Fused LayerNorm + QKV projection
        self.ln_qkv = te.LayerNormLinear(
            hidden_size, 3 * hidden_size, eps=layernorm_eps, bias=True
        )
        self.attention = te.DotProductAttention(
            num_attention_heads=num_attention_heads,
            kv_channels=self.kv_channels,
            attention_dropout=attention_dropout,
            attn_mask_type="causal",
        )
        self.projection = te.Linear(hidden_size, hidden_size, bias=True)
        self.dropout1 = nn.Dropout(hidden_dropout)

        # Fused LayerNorm + MLP
        self.ln_mlp = te.LayerNormMLP(
            hidden_size, ffn_hidden_size, eps=layernorm_eps, bias=True
        )
        self.dropout2 = nn.Dropout(hidden_dropout)

    def forward(
        self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass with fused TE modules.

        Args:
            x: Input tensor of shape [seq_len, batch, hidden_size].
            attention_mask: Optional attention mask.

        Returns:
            Output tensor of the same shape.
        """
        res = x

        # Fused LayerNorm + QKV projection
        qkv = self.ln_qkv(x)
        qkv = qkv.view(
            qkv.size(0), qkv.size(1),
            self.num_attention_heads, 3 * self.kv_channels,
        )
        q, k, v = torch.split(qkv, qkv.size(3) // 3, dim=3)

        x = self.attention(q, k, v, attention_mask)
        x = self.projection(x)
        x = self.dropout1(x)
        x = res + x

        # Fused LayerNorm + MLP
        res = x
        x = self.ln_mlp(x)
        x = self.dropout2(x)

        return x + res
