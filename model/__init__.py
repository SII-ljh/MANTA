"""MANTA model package: encoder-decoder compression, Elastic Allocator, and adapter I/O."""
from model.adapter_checkpoint import freeze_decoder, freeze_encoder, load_adapter, save_adapter
from model.elastic_allocator import K_CHOICES, ElasticAllocator, log1mexp, monotone_keep_logprob
from model.kv_cache import (
    concat_past_key_values_by_layer,
    extract_full_kv,
    truncate_kv_to_k,
    truncate_single_chunk_kv,
)
from model.lora_layers import LinearLoraLayer, attach_encoder_lora
from model.modeling_manta import CompressLLM, get_model
from model.tolerance_oracle import (
    allocator_loss,
    compute_oracle_k,
    compute_oracle_k_per_chunk,
    oracle_to_keep_labels,
)

__all__ = [
    "K_CHOICES",
    "CompressLLM",
    "ElasticAllocator",
    "LinearLoraLayer",
    "allocator_loss",
    "attach_encoder_lora",
    "compute_oracle_k",
    "compute_oracle_k_per_chunk",
    "concat_past_key_values_by_layer",
    "extract_full_kv",
    "freeze_decoder",
    "freeze_encoder",
    "get_model",
    "load_adapter",
    "log1mexp",
    "monotone_keep_logprob",
    "oracle_to_keep_labels",
    "save_adapter",
    "truncate_kv_to_k",
    "truncate_single_chunk_kv",
]
