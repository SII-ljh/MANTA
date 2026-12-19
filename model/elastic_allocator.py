"""Elastic Allocator and monotone prefix survival probabilities."""
import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

# Default candidate allocations per chunk (Matryoshka-token ladder).
K_CHOICES = [1, 2, 4, 8, 16, 32]

_LOG_HALF = math.log(0.5)


def log1mexp(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable log(1 - exp(x)) for x <= 0 (Maechler 2012)."""
    x = x.clamp(max=-1e-7)
    return torch.where(
        x > _LOG_HALF,
        torch.log(-torch.expm1(x)),
        torch.log1p(-torch.exp(x)),
    )


def monotone_keep_logprob(hazard_logit: torch.Tensor):
    """Compute monotone non-increasing prefix survival log-probabilities.

    Args:
        hazard_logit: Tensor of shape `[..., m]` containing per-Matryoshka-token
            continuation logits `a_i`.

    Returns:
        Tuple `(log_p, log1m_p)` of the same shape, where:
            `log_p[..., i] = sum_{j <= i} logsigmoid(a_j)` (non-increasing)
            `log1m_p = log(1 - exp(log_p))`
    """
    log_h = F.logsigmoid(hazard_logit)
    log_p = torch.cumsum(log_h, dim=-1)
    log1m_p = log1mexp(log_p)
    return log_p, log1m_p


class ElasticAllocator(nn.Module):
    """Elastic Allocator predicting per-chunk Matryoshka-token counts conditioned on epsilon."""

    def __init__(
        self,
        num_layers: int = 32,
        d_kv: int = 4096,
        d_layer_low: int = 4,
        max_tokens: int = 32,
        d_hidden: int = 256,
        attn_heads: int = 4,
        eps_embed_dim: int = 64,
        pos_weight: float = 2.0,
    ):
        """Initialize the Elastic Allocator.

        Args:
            num_layers: Number of encoder transformer layers.
            d_kv: Per-layer concatenated KV width (`num_kv_heads * head_dim`).
            d_layer_low: Low-rank projection width per layer for K and V.
            max_tokens: Maximum number of Matryoshka tokens per chunk.
            d_hidden: Internal hidden width of the allocator.
            attn_heads: Number of self-attention heads mixing Matryoshka tokens within a chunk.
            eps_embed_dim: Intermediate width of the tolerance embedding MLP.
            pos_weight: Positive-class weight used in weighted BCE; sets the calibrated
                inference threshold `pos_weight / (1 + pos_weight)`.
        """
        super().__init__()
        self.num_layers = num_layers
        self.d_layer_low = d_layer_low
        self.max_tokens = max_tokens
        # Match the inference threshold to the weighted BCE objective.
        self.pos_weight = float(pos_weight)
        self.keep_threshold = self.pos_weight / (1.0 + self.pos_weight)

        # Project K and V at each layer, then fuse across layers.
        self.layer_proj = nn.ModuleList(
            [nn.Linear(d_kv, d_layer_low) for _ in range(num_layers)]
        )
        self.input_proj = nn.Linear(num_layers * 2 * d_layer_low, d_hidden)

        # Additive tolerance (epsilon) conditioning.
        self.eps_proj = nn.Sequential(
            nn.Linear(1, eps_embed_dim),
            nn.GELU(),
            nn.Linear(eps_embed_dim, d_hidden),
        )

        # Learnable Matryoshka-token position embeddings within each chunk.
        self.pos_emb = nn.Parameter(torch.zeros(max_tokens, d_hidden))
        nn.init.normal_(self.pos_emb, std=0.02)

        # Self-attention mixer over the ordered Matryoshka tokens in each chunk.
        self.attn = nn.MultiheadAttention(d_hidden, num_heads=attn_heads, batch_first=True)
        self.norm = nn.LayerNorm(d_hidden)

        # Positive bias initialization starts allocation near the full prefix.
        self.head = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, 1),
        )
        nn.init.normal_(self.head[-1].weight, std=1e-3)
        nn.init.constant_(self.head[-1].bias, 4.0)

    def _reduce_kv(self, compressed_kv: torch.Tensor) -> torch.Tensor:
        """Project layerwise compressed key/value states to allocator features."""
        compressed_kv = compressed_kv.float()
        B, L, _, total_M, _ = compressed_kv.shape
        reduced = []
        for l in range(L):
            kv_l = compressed_kv[:, l].permute(0, 2, 1, 3).contiguous()  # [B, total_M, 2, d_kv]
            reduced.append(self.layer_proj[l](kv_l))                     # [B, total_M, 2, d_layer_low]
        x = torch.stack(reduced, dim=2)                                  # [B, total_M, L, 2, d_layer_low]
        return x.reshape(B, total_M, L * 2 * self.d_layer_low)

    def forward(self, compressed_kv: torch.Tensor, per_chunk_mem_sizes, epsilon: torch.Tensor):
        """Return per-chunk continuation logits conditioned on tolerance `epsilon`."""
        B = compressed_kv.shape[0]
        x_red = self._reduce_kv(compressed_kv)  # [B, total_M, reduced_dim] (fp32)

        if epsilon.dim() == 0:
            epsilon = epsilon.expand(B)
        cond = self.eps_proj(epsilon.view(B, 1).float())  # [B, d_hidden]
        h_all = self.input_proj(x_red) + cond.unsqueeze(1)  # [B, total_M, d_hidden]

        logit_list = []
        offset = 0
        for m_c in per_chunk_mem_sizes:
            if m_c > self.max_tokens:
                raise ValueError(
                    f"Chunk has {m_c} Matryoshka tokens, exceeding allocator max_tokens={self.max_tokens}"
                )
            chunk_x = h_all[:, offset : offset + m_c, :] + self.pos_emb[:m_c].unsqueeze(0)
            mixed, _ = self.attn(chunk_x, chunk_x, chunk_x, need_weights=False)
            chunk_x = self.norm(chunk_x + mixed)
            logit_list.append(self.head(chunk_x).squeeze(-1))  # [B, m_c]
            offset += m_c
        return logit_list

    def logits_to_k(
        self,
        logit_list,
        threshold: Optional[float] = None,
        min_k: int = 1,
    ):
        """Convert continuation logits into per-chunk Matryoshka-token counts."""
        if threshold is None:
            threshold = self.keep_threshold
        ks = []
        with torch.no_grad():
            for logit in logit_list:
                log_p, _ = monotone_keep_logprob(logit.detach())
                above = (log_p.exp() > threshold).long()
                min_eff = min(min_k, logit.size(-1))
                ks_chunk = torch.cumprod(above, dim=-1).sum(dim=-1).clamp(min=min_eff)
                ks.append(ks_chunk.cpu().tolist())
        return ks, [row[0] for row in ks]

    def predict_k(
        self,
        compressed_kv: torch.Tensor,
        per_chunk_mem_sizes,
        epsilon: torch.Tensor,
        threshold: Optional[float] = None,
        min_k: int = 1,
    ):
        """Predict per-chunk Matryoshka-token counts by thresholding survival probabilities.

        `k_c = #{i : p_i > threshold}`, where `p_i = prod_{j <= i} sigmoid(a_j)` is
        monotone non-increasing by construction. When `threshold` is None, uses the
        weighted-BCE calibrated boundary `pos_weight / (1 + pos_weight)`.

        Returns:
            ks: `list[list[int]]` of shape `[num_chunks][B]`, each entry in `[min(min_k, m_c), m_c]`.
            ks_b0: `list[int]` convenience view for batch index 0.
        """
        logit_list = self.forward(compressed_kv, per_chunk_mem_sizes, epsilon)
        return self.logits_to_k(logit_list, threshold=threshold, min_k=min_k)
