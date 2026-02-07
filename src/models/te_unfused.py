"""
Step 2: Replace PyTorch modules with TE equivalents.

Swaps torch.nn.Linear with te.Linear and torch.nn.LayerNorm with
te.LayerNorm. These are drop-in replacements that add FP8 scaling
factor management internally. Model behavior is identical to the
baseline at this stage (no FP8 is enabled yet).
"""

from typing import Optional

import torch
import torch.nn as nn
import transformer_engine.pytorch as te

from src.utils.attention import DotProductAttention


class TEUnfusedMLP(nn.Module):
    """MLP using TE Linear modules.

    Drop-in replacement for PyTorchMLP that uses te.Linear instead
    of torch.nn.Linear.

    Args:
        hidden_size: Model dimension (input and output size).
        ffn_hidden_size: Intermediate dimension of the MLP.
    """

    def __init__(self, hidden_size: int, ffn_hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.ffn_hidden_size = ffn_hidden_size
        self.linear1 = te.Linear(hidden_size, ffn_hidden_size, bias=True)
        self.linear2 = te.Linear(ffn_hidden_size, hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: te.Linear -> GELU -> te.Linear.

        Args:
            x: Input tensor of shape [seq_len, batch, hidden_size].

        Returns:
            Output tensor of the same shape.
        """
        x = self.linear1(x)
        x = torch.nn.functional.gelu(x, approximate="tanh")
        x = self.linear2(x)
        return x


class TEUnfusedTransformerLayer(nn.Module):
    """Transformer layer using basic TE modules (no fused ops yet).

    Replaces torch.nn.LayerNorm with te.LayerNorm and torch.nn.Linear
    with te.Linear. Still uses the pure-PyTorch DotProductAttention.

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
        self.ln1 = te.LayerNorm(hidden_size, eps=layernorm_eps)
        self.qkv_projection = te.Linear(hidden_size, 3 * hidden_size, bias=True)
        self.attention = DotProductAttention(
            num_attention_heads=num_attention_heads,
            kv_channels=self.kv_channels,
            attention_dropout=attention_dropout,
        )
        self.projection = te.Linear(hidden_size, hidden_size, bias=True)
        self.dropout1 = nn.Dropout(hidden_dropout)
        self.ln2 = te.LayerNorm(hidden_size, eps=layernorm_eps)
        self.mlp = TEUnfusedMLP(
            hidden_size=hidden_size, ffn_hidden_size=ffn_hidden_size
        )
        self.dropout2 = nn.Dropout(hidden_dropout)

    def forward(
        self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass through the TE-unfused Transformer layer.

        Args:
            x: Input tensor of shape [seq_len, batch, hidden_size].
            attention_mask: Optional boolean attention mask.

        Returns:
            Output tensor of the same shape.
        """
        res = x
        x = self.ln1(x)

        # Fused QKV projection and split
        qkv = self.qkv_projection(x)
        qkv = qkv.view(
            qkv.size(0), qkv.size(1),
            self.num_attention_heads, 3 * self.kv_channels,
        )
        q, k, v = torch.split(qkv, qkv.size(3) // 3, dim=3)

        x = self.attention(q, k, v, attention_mask)
        x = self.projection(x)
        x = self.dropout1(x)
        x = res + x

        # MLP sub-layer with residual
        res = x
        x = self.ln2(x)
        x = self.mlp(x)
        x = self.dropout2(x)

        return x + res
