"""LoRA adapter layer and encoder attachment helper for MANTA."""
import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn


class LinearLoraLayer(nn.Module):
    """Low-rank adapter wrapping a frozen linear projection (with optional frozen bias)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int,
        weight: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        if weight is None:
            weight = torch.empty((out_features, in_features))
            nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
        self.weight = nn.Parameter(weight, requires_grad=False)
        if bias is not None:
            self.bias = nn.Parameter(bias, requires_grad=False)
        else:
            self.register_parameter("bias", None)

        self.scale = 2  # Fixed alpha / r scaling factor (alpha = 2 * r)
        self.lora_A = nn.Parameter(
            torch.zeros((in_features, r), device=self.weight.device, dtype=self.weight.dtype),
            requires_grad=True,
        )
        self.lora_B = nn.Parameter(
            torch.zeros((r, out_features), device=self.weight.device, dtype=self.weight.dtype),
            requires_grad=True,
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias) + self.scale * (x @ self.lora_A @ self.lora_B)


def attach_encoder_lora(module: nn.Module, r: int = 128, target_names=("q_proj", "v_proj")) -> None:
    """Recursively wrap attention projections in `target_names` with rank-`r` LoRA adapters."""
    for name, child in module.named_children():
        if isinstance(child, nn.Linear) and name in target_names:
            bias = child.bias.detach().clone() if child.bias is not None else None
            setattr(
                module,
                name,
                LinearLoraLayer(
                    child.in_features,
                    child.out_features,
                    r=r,
                    weight=child.weight.detach().clone(),
                    bias=bias,
                ),
            )
        else:
            attach_encoder_lora(child, r=r, target_names=target_names)
