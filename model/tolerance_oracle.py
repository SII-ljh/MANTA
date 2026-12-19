"""Oracle allocation targets and weighted monotone BCE loss for the Elastic Allocator."""
import torch

from model.elastic_allocator import K_CHOICES, monotone_keep_logprob


def compute_oracle_k(
    losses_per_k,
    L_full: torch.Tensor,
    epsilon: torch.Tensor,
    k_choices=K_CHOICES,
    relative: bool = False,
    eps_floor: float = 1e-3,
) -> torch.Tensor:
    """Compute per-sample oracle allocation `min{k in k_choices : criterion(k) < epsilon}`."""
    B = L_full.shape[0]
    K_max = max(k_choices)
    oracle = torch.full((B,), K_max, device=L_full.device, dtype=torch.long)
    denom = L_full.clamp(min=eps_floor) if relative else None
    for k in sorted(k_choices):
        if k not in losses_per_k:
            continue
        diff = losses_per_k[k] - L_full
        criterion = diff / denom if relative else diff
        satisfied = (criterion < epsilon) & (oracle == K_max)
        oracle = torch.where(satisfied, torch.full_like(oracle, k), oracle)
    return oracle


def compute_oracle_k_per_chunk(
    losses_per_chunk_per_k,
    L_full: torch.Tensor,
    epsilon: torch.Tensor,
    k_choices=K_CHOICES,
    relative: bool = False,
    eps_floor: float = 1e-3,
):
    """Compute per-chunk oracle Matryoshka-token counts."""
    return [
        compute_oracle_k(
            losses_c,
            L_full,
            epsilon,
            k_choices,
            relative=relative,
            eps_floor=eps_floor,
        )
        for losses_c in losses_per_chunk_per_k
    ]


def oracle_to_keep_labels(oracle_k: torch.Tensor, max_tokens: int) -> torch.Tensor:
    """Convert integer oracle counts `[B]` into step-function targets `[B, max_tokens]`."""
    idx = torch.arange(max_tokens, device=oracle_k.device).unsqueeze(0) + 1
    return (oracle_k.unsqueeze(-1) >= idx).float()


def allocator_loss(
    logit_list,
    per_chunk_mem_sizes,
    oracle_per_chunk,
    pos_weight: float = 2.0,
) -> torch.Tensor:
    """Compute weighted binary cross-entropy on monotone survival probabilities."""
    total_loss = 0.0
    total_positions = 0
    for logit, m_c, oracle_c in zip(logit_list, per_chunk_mem_sizes, oracle_per_chunk):
        target = oracle_to_keep_labels(oracle_c, m_c).to(logit.device)
        log_p, log1m_p = monotone_keep_logprob(logit)
        loss = -(pos_weight * target * log_p + (1.0 - target) * log1m_p)
        total_loss = total_loss + loss.sum()
        total_positions += logit.numel()
    return total_loss / max(total_positions, 1)
