"""Compressed KV cache helpers for chunk concatenation and prefix truncation."""
import torch


def extract_full_kv(encoder_past_key_values):
    """Stack layerwise compressed KV tuples into `[B, L, 2, total_M, num_kv_heads * head_dim]`."""
    stacked = []
    for K_l, V_l in encoder_past_key_values:
        B, NH, M, HD = K_l.shape
        K_flat = K_l.transpose(1, 2).reshape(B, M, NH * HD)
        V_flat = V_l.transpose(1, 2).reshape(B, M, NH * HD)
        stacked.append(torch.stack([K_flat, V_flat], dim=1))
    return torch.stack(stacked, dim=1)


def concat_past_key_values_by_layer(all_trimmed_past_key_values):
    """Concatenate per-chunk trimmed KV caches along the sequence dimension."""
    if len(all_trimmed_past_key_values) == 1:
        return all_trimmed_past_key_values[0]
    num_layers = len(all_trimmed_past_key_values[0])
    return tuple(
        (
            torch.cat([trimmed[layer_idx][0] for trimmed in all_trimmed_past_key_values], dim=2),
            torch.cat([trimmed[layer_idx][1] for trimmed in all_trimmed_past_key_values], dim=2),
        )
        for layer_idx in range(num_layers)
    )


def _build_keep_indices(per_chunk_mem_sizes, k_per_chunk, device):
    """Build flat indices for the leading `k_c` Matryoshka tokens in each chunk."""
    keep_idx_parts = []
    offset = 0
    for m, k in zip(per_chunk_mem_sizes, k_per_chunk):
        k_eff = min(int(k), int(m))
        keep_idx_parts.append(torch.arange(offset, offset + k_eff, device=device))
        offset += m
    return torch.cat(keep_idx_parts, dim=0)


def truncate_kv_to_k(encoder_past_key_values, k, per_chunk_mem_sizes):
    """Retain the leading `k` (int or per-chunk list) Matryoshka tokens in each chunk."""
    if isinstance(k, int):
        k_per_chunk = [k] * len(per_chunk_mem_sizes)
    else:
        k_per_chunk = list(k)
        assert len(k_per_chunk) == len(per_chunk_mem_sizes)

    # Fast path: keeping the full prefix of every chunk requires no tensor copy.
    if all(int(ki) >= int(mi) for ki, mi in zip(k_per_chunk, per_chunk_mem_sizes)):
        return encoder_past_key_values

    device = encoder_past_key_values[0][0].device
    keep_idx = _build_keep_indices(per_chunk_mem_sizes, k_per_chunk, device)
    return tuple(
        (K.index_select(2, keep_idx), V.index_select(2, keep_idx))
        for (K, V) in encoder_past_key_values
    )


def truncate_single_chunk_kv(
    encoder_past_key_values, per_chunk_mem_sizes, target_chunk: int, k: int
):
    """Truncate a single chunk to `k` Matryoshka tokens while keeping all other chunks full."""
    k_per_chunk = list(per_chunk_mem_sizes)
    k_per_chunk[target_chunk] = min(int(k), int(per_chunk_mem_sizes[target_chunk]))
    return truncate_kv_to_k(encoder_past_key_values, k_per_chunk, per_chunk_mem_sizes)
