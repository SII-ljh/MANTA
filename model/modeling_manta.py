"""Core MANTA encoder-decoder compression model (`CompressLLM`) and model factory."""
import math
import random

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from model.adapter_checkpoint import freeze_decoder, freeze_encoder, load_adapter, save_adapter
from model.elastic_allocator import (
    K_CHOICES,
    ElasticAllocator,
    log1mexp,
    monotone_keep_logprob,
)
from model.kv_cache import (
    _build_keep_indices,
    concat_past_key_values_by_layer,
    extract_full_kv,
    truncate_kv_to_k,
    truncate_single_chunk_kv,
)
from model.lora_layers import LinearLoraLayer, attach_encoder_lora
from model.tolerance_oracle import (
    allocator_loss,
    compute_oracle_k,
    compute_oracle_k_per_chunk,
    oracle_to_keep_labels,
)


def _patch_qwen2_rope_full_cache() -> None:
    """Keep Qwen2 rotary caches indexable by MANTA position IDs."""
    try:
        import transformers.models.qwen2.modeling_qwen2 as _q
    except Exception:
        return
    RE = getattr(_q, "Qwen2RotaryEmbedding", None)
    if RE is None or getattr(RE, "_manta_full_cache_patched", False):
        return
    # Only cached rotary implementations (forward(x, seq_len) + cos_cached) need this patch.
    if not (hasattr(RE, "_set_cos_sin_cache") and hasattr(RE, "forward")):
        return

    def _full_cache_forward(self, x, seq_len=None):
        if seq_len is not None and int(seq_len) > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=int(seq_len), device=x.device, dtype=x.dtype)
        return (self.cos_cached.to(dtype=x.dtype), self.sin_cached.to(dtype=x.dtype))

    RE.forward = _full_cache_forward
    RE._manta_full_cache_patched = True


# Apply at import so every Qwen2 backbone constructed in this process inherits the fix.
_patch_qwen2_rope_full_cache()


def _resolve_device_and_dtype(device_rank):
    rank_str = str(device_rank)
    if rank_str == "cpu":
        return "cpu", torch.float32
    if rank_str.startswith("cuda"):
        return rank_str, torch.bfloat16
    return f"cuda:{rank_str}", torch.bfloat16


class CompressLLM(torch.nn.Module):
    """MANTA encoder-decoder context compression model with optional Elastic Allocator."""

    def __init__(self, model_id, mem_size, compress_ratio, device_rank, task_config):
        super().__init__()
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        device_map, dtype = _resolve_device_and_dtype(device_rank)

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, device_map=device_map
        )
        self.decoder = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, device_map=device_map
        )
        freeze_decoder(self.decoder)

        self.device = device_map
        self.task_config = task_config
        config = self.model.config
        self.vocab_size = config.vocab_size
        self.chunk_size = task_config["chunk_size"]
        self.compress_ratio = compress_ratio
        self.mem_size = mem_size

        # Learnable per-Matryoshka-token role embeddings and special prompt tokens.
        # Keep special_tokens shaped [2, hidden_size] (index 1 is the LM separator token)
        # for exact checkpoint state_dict compatibility.
        embed_weight = self.model.model.embed_tokens.weight
        self.role_tokens = nn.Parameter(
            embed_weight.new_zeros((mem_size, config.hidden_size)), requires_grad=True
        )
        self.special_tokens = nn.Parameter(
            embed_weight.new_zeros((2, config.hidden_size)), requires_grad=True
        )
        nn.init.normal_(self.role_tokens, mean=0.0, std=0.02)
        nn.init.normal_(
            self.special_tokens,
            mean=torch.mean(embed_weight).item(),
            std=torch.std(embed_weight).item(),
        )

        # Elastic Allocator.
        self.use_allocator = bool(task_config.get("use_allocator", False))
        if self.use_allocator:
            num_kv_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
            head_dim = config.hidden_size // config.num_attention_heads
            self.allocator = ElasticAllocator(
                num_layers=config.num_hidden_layers,
                d_kv=num_kv_heads * head_dim,
                d_layer_low=int(task_config.get("allocator_d_layer_low", 4)),
                max_tokens=int(task_config.get("mem_size", mem_size)),
                d_hidden=int(task_config.get("allocator_hidden", 256)),
                attn_heads=int(task_config.get("allocator_attn_heads", 4)),
                eps_embed_dim=int(task_config.get("allocator_eps_embed_dim", 64)),
                pos_weight=float(task_config.get("allocator_pos_weight", 2.0)),
            ).to(self.device)
        else:
            self.allocator = None

        # Updated by the trainer each optimizer step for warmup gating and loss ramping.
        self._global_step = 0

    def _sample_matryoshka_k(self):
        """Sample a single Matryoshka-token count per chunk when fixed-k training is active."""
        if not (self.task_config.get("use_matryoshka", False) and self.training):
            return None
        ks = self.task_config.get("matryoshka_ks", [1, 2, 4, 8, 16, self.mem_size])
        weights = self.task_config.get("matryoshka_weights", [2.0, 1.0, 1.0, 1.0, 1.0, 2.0])
        return random.choices(ks, weights=weights, k=1)[0]

    def forward(self, inputs):
        """Run training forward pass (Elastic Allocator branch or fixed-k Matryoshka branch)."""
        if self.use_allocator:
            return self._forward_allocator(inputs)

        if not self.task_config.get("use_lm_loss", True):
            raise ValueError("use_lm_loss must be True for fixed-k training")
        if not (self.task_config.get("is_pretrain", False) or self.task_config.get("is_sft", False)):
            raise ValueError("task_config must enable either is_pretrain or is_sft")

        loss_info = {}
        truncate_k = self._sample_matryoshka_k()
        if truncate_k is not None:
            loss_info["matryoshka_k"] = truncate_k

        encoder_past_key_values, end_idx, _ = self.compress(inputs, truncate_k=truncate_k)
        lm_loss = self._decoder_lm_loss_for_pkv(
            inputs, encoder_past_key_values, end_idx, reduction="mean"
        )
        loss_info["lm_loss"] = lm_loss.item()
        loss_info["loss"] = float(lm_loss.detach().cpu())
        return {"loss": lm_loss, "loss_info": loss_info}

    def compute_num_chunks(self, total_length: int) -> int:
        assert total_length > 0
        return math.ceil(total_length / self.chunk_size)

    def get_uniform_position_ids(self, x_1: int, x_n: int, ratio: int, device=None):
        start = x_1 + (ratio - 1) // 2
        if start >= x_n:
            start = x_1
        if device is None:
            device = self.role_tokens.device
        return torch.arange(start, x_n, step=ratio, device=device).unsqueeze(0)

    def compress(self, inputs, truncate_k=None, truncate_k_per_chunk=None):
        """Encode context chunks into a compressed KV representation.

        Args:
            inputs: Mapping containing `input_ids` of shape `[B, L]`.
            truncate_k: Optional uniform Matryoshka-token count (int) or per-chunk list.
            truncate_k_per_chunk: Optional explicit per-chunk list of Matryoshka-token counts.

        Returns:
            Tuple `(encoder_past_key_values, end_idx, per_chunk_mem_sizes)`.
        """
        _, total_length = inputs["input_ids"].size()
        num_chunks = self.compute_num_chunks(total_length)

        if truncate_k_per_chunk is not None:
            k_list = list(truncate_k_per_chunk)
            assert len(k_list) == num_chunks, (
                f"truncate_k_per_chunk length {len(k_list)} != num_chunks {num_chunks}"
            )
        elif isinstance(truncate_k, (list, tuple)):
            k_list = list(truncate_k)
            assert len(k_list) == num_chunks, (
                f"truncate_k (list) length {len(k_list)} != num_chunks {num_chunks}"
            )
        elif truncate_k is None:
            k_list = None
        else:
            k_list = [int(truncate_k)] * num_chunks

        end_idx = 0
        per_chunk_mem_sizes = []
        all_trimmed_past_key_values = []
        encoder_backbone = self.model.model

        for chunk_idx in range(num_chunks):
            start_idx = chunk_idx * self.chunk_size
            end_idx = min((chunk_idx + 1) * self.chunk_size, total_length)
            chunk_input_ids = inputs["input_ids"][:, start_idx:end_idx]
            inputs_embeds = encoder_backbone.embed_tokens(chunk_input_ids)

            bsz, seq_len, emb_size = inputs_embeds.size()
            position_ids = torch.arange(
                start_idx + 1, end_idx + 1, device=inputs_embeds.device
            ).unsqueeze(0)
            mem_position_ids = self.get_uniform_position_ids(
                x_1=start_idx + 1,
                x_n=end_idx + 1,
                ratio=self.compress_ratio,
                device=inputs_embeds.device,
            )
            current_mem_size = mem_position_ids.size(1)
            if current_mem_size > self.mem_size:
                raise ValueError(
                    f"Chunk generated {current_mem_size} Matryoshka tokens, "
                    f"exceeding mem_size={self.mem_size} "
                    f"(chunk_size={self.chunk_size}, compress_ratio={self.compress_ratio})"
                )

            # Add role embeddings at full Matryoshka-token positions before any prefix truncation.
            encode_inputs_embeds = inputs_embeds.clone()
            role_embeds = (
                self.role_tokens[:current_mem_size, :]
                .unsqueeze(0)
                .expand(bsz, current_mem_size, emb_size)
            )
            mem_real_idx = mem_position_ids.squeeze(0) - 1 - start_idx
            encode_inputs_embeds.index_add_(1, mem_real_idx, role_embeds)

            # Call the transformer backbone directly to skip the unused lm_head projection.
            if self.task_config["use_pe"]:
                attention_mask = torch.zeros(
                    (1, 1, seq_len, seq_len),
                    device=inputs_embeds.device,
                    dtype=inputs_embeds.dtype,
                )
                outputs = encoder_backbone(
                    position_ids=position_ids,
                    inputs_embeds=encode_inputs_embeds,
                    attention_mask=attention_mask,
                    use_cache=True,
                )
            else:
                outputs = encoder_backbone(inputs_embeds=encode_inputs_embeds, use_cache=True)

            # Prefix truncation: keep the leading k Matryoshka tokens for this chunk.
            chunk_k = None if k_list is None else int(k_list[chunk_idx])
            kept = min(chunk_k, current_mem_size) if chunk_k is not None else current_mem_size
            kept_mem_real_idx = mem_real_idx[:kept]
            per_chunk_mem_sizes.append(kept)

            trimmed_past_key_values = tuple(
                (layer_key[:, :, kept_mem_real_idx, :], layer_value[:, :, kept_mem_real_idx, :])
                for layer_key, layer_value in outputs.past_key_values
            )
            all_trimmed_past_key_values.append(trimmed_past_key_values)

        encoder_past_key_values = concat_past_key_values_by_layer(all_trimmed_past_key_values)
        return encoder_past_key_values, end_idx, per_chunk_mem_sizes

    def _decoder_lm_loss_for_pkv(
        self, inputs, past_key_values, end_idx, reduction: str = "mean"
    ):
        """Compute decoder LM loss conditioned on a compressed KV representation.

        Supports both Stage 1 pretraining (`is_sft=False`) and Stage 2 QA SFT (`is_sft=True`).
        Returns a scalar when `reduction='mean'` or a `[B]` tensor when `reduction='none'`.
        """
        is_sft = bool(self.task_config.get("is_sft", False))
        targets = inputs["instruction_target" if is_sft else "lm_targets"]

        lm_target_emb = self.decoder.model.embed_tokens(inputs["lm_targets"][:, :-1])
        bsz, seq_len, emb_size = lm_target_emb.size()
        expand_lm_token = self.special_tokens[1:2].unsqueeze(0).expand(bsz, 1, emb_size)
        lm_emb = torch.cat([expand_lm_token, lm_target_emb], dim=1)

        decoder_kwargs = {"inputs_embeds": lm_emb, "past_key_values": past_key_values}
        if self.task_config["use_pe"]:
            decoder_kwargs["position_ids"] = torch.arange(
                end_idx, end_idx + seq_len + 1, device=lm_target_emb.device
            ).unsqueeze(0)
        outputs = self.decoder(**decoder_kwargs)

        # In SFT mode, drop the separator logit to align with shifted instruction_target labels.
        logits = outputs.logits[:, 1:] if is_sft else outputs.logits

        if reduction == "none":
            tgt_flat = targets.reshape(-1).to(logits.device)
            per_token = F.cross_entropy(
                logits.reshape(-1, self.vocab_size).contiguous(),
                tgt_flat.contiguous(),
                ignore_index=-100,
                reduction="none",
            ).view(targets.shape)
            mask = (targets != -100).float().to(logits.device)
            return (per_token * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)

        return self.loss_fct(
            logits.contiguous().view(-1, self.vocab_size),
            targets.contiguous().view(-1).to(logits.device),
        )

    def _forward_allocator(self, inputs):
        """Joint MANTA training step: Matryoshka encoder loss + Elastic Allocator BCE."""
        B = inputs["input_ids"].size(0)
        assert B == 1, (
            f"Elastic Allocator training requires batch_size_per_device=1; got B={B}"
        )
        loss_info = {}

        # 1) Encode full compressed representation once.
        encoder_past_key_values_full, end_idx, per_chunk_mem_sizes = self.compress(
            inputs, truncate_k=None
        )
        N_chunks = len(per_chunk_mem_sizes)
        device = inputs["input_ids"].device

        K_choices = list(self.task_config.get("k_choices", K_CHOICES))
        K_max = max(K_choices)
        eps_grid = torch.tensor(
            self.task_config.get("eps_grid", [0.01, 0.05, 0.1, 0.2, 0.3]),
            device=device,
            dtype=torch.float32,
        )
        allocator_warmup_skip = int(self.task_config.get("allocator_warmup_skip", 5000))
        allocator_ramp_steps = int(self.task_config.get("allocator_ramp_steps", 5000))
        alpha_max = float(self.task_config.get("alpha_max", 1.0))
        global_step = int(getattr(self, "_global_step", 0))

        # 2) Matryoshka nesting loss across prefix lengths.
        mks_weights = self.task_config.get(
            "matryoshka_weights", [2.0, 1.0, 1.0, 1.0, 1.0, 2.0]
        )
        if len(mks_weights) != len(K_choices):
            mks_weights = [1.0] * len(K_choices)

        if bool(self.task_config.get("matryoshka_all_k", True)):
            w_sum = float(sum(mks_weights)) or 1.0
            m_loss = None
            for k_c, w_c in zip(K_choices, mks_weights):
                pkv_k = truncate_kv_to_k(
                    encoder_past_key_values_full, k_c, per_chunk_mem_sizes
                )
                l_k = self._decoder_lm_loss_for_pkv(
                    inputs, pkv_k, end_idx, reduction="mean"
                )
                loss_info[f"m_loss_k{k_c}"] = float(l_k.detach().cpu())
                term = (w_c / w_sum) * l_k
                m_loss = term if m_loss is None else m_loss + term
            loss_info["matryoshka_k"] = -1  # all-k mode sentinel
        else:
            k_sample = random.choices(K_choices, weights=mks_weights, k=1)[0]
            loss_info["matryoshka_k"] = k_sample
            pkv_sample = truncate_kv_to_k(
                encoder_past_key_values_full, k_sample, per_chunk_mem_sizes
            )
            m_loss = self._decoder_lm_loss_for_pkv(
                inputs, pkv_sample, end_idx, reduction="mean"
            )
        loss_info["m_loss"] = float(m_loss.detach().cpu())

        warmup_active = global_step < allocator_warmup_skip
        loss_info["warmup_phase"] = bool(warmup_active)
        if warmup_active:
            loss_info["alpha"] = 0.0
            loss_info["loss"] = float(m_loss.detach().cpu())
            return {"loss": m_loss, "loss_info": loss_info}

        # 3) Reference full-representation loss L_full (detached), cached by effective prefix tuple.
        full_key = tuple(per_chunk_mem_sizes)
        loss_cache = {}
        with torch.no_grad():
            L_full = self._decoder_lm_loss_for_pkv(
                inputs, encoder_past_key_values_full, end_idx, reduction="none"
            )
            loss_cache[full_key] = L_full
        loss_info["L_full_mean"] = float(L_full.mean().cpu())

        # 4) Sample tolerance epsilon from the discrete tolerance grid.
        eps_idx = torch.randint(0, len(eps_grid), (B,), device=device)
        epsilon = eps_grid[eps_idx]
        loss_info["eps_mean"] = float(epsilon.mean().cpu())

        # 5) Single Elastic Allocator forward pass: reuse logits for both self-ref context and BCE.
        compressed_kv = extract_full_kv(encoder_past_key_values_full).detach()
        logit_list = self.allocator(compressed_kv, per_chunk_mem_sizes, epsilon)
        _, k_pred_b0 = self.allocator.logits_to_k(logit_list)
        if N_chunks > 0:
            loss_info["pred_mean_k"] = float(sum(k_pred_b0) / N_chunks)

        oracle_ctx = str(self.task_config.get("oracle_context_mode", "selfref"))
        base_k_list = list(k_pred_b0) if oracle_ctx == "selfref" else [K_max] * N_chunks
        loss_info["oracle_ctx_kmax"] = oracle_ctx != "selfref"

        # 6) Evaluate per-chunk, per-k decoder losses (detached, deduplicated by effective k).
        losses_per_chunk_per_k = []
        with torch.no_grad():
            for c in range(N_chunks):
                L_ck = {}
                for k in K_choices:
                    k_list = list(base_k_list)
                    k_list[c] = k
                    eff_key = tuple(
                        min(int(ki), int(mi)) for ki, mi in zip(k_list, per_chunk_mem_sizes)
                    )
                    if eff_key not in loss_cache:
                        pkv = truncate_kv_to_k(
                            encoder_past_key_values_full, k_list, per_chunk_mem_sizes
                        )
                        loss_cache[eff_key] = self._decoder_lm_loss_for_pkv(
                            inputs, pkv, end_idx, reduction="none"
                        )
                    L_ck[k] = loss_cache[eff_key]
                losses_per_chunk_per_k.append(L_ck)

        oracle_relative = bool(self.task_config.get("oracle_relative_eps", True))
        oracle_floor = float(self.task_config.get("oracle_eps_floor", 1e-3))
        oracle_per_chunk = compute_oracle_k_per_chunk(
            losses_per_chunk_per_k,
            L_full,
            epsilon,
            K_choices,
            relative=oracle_relative,
            eps_floor=oracle_floor,
        )
        loss_info["oracle_relative"] = oracle_relative
        loss_info["oracle_floor"] = oracle_floor

        # 7) Weighted monotone BCE loss on allocator logits.
        pos_weight = float(self.task_config.get("allocator_pos_weight", 2.0))
        alloc_loss = allocator_loss(
            logit_list, per_chunk_mem_sizes, oracle_per_chunk, pos_weight=pos_weight
        )
        loss_info["alloc_loss"] = float(alloc_loss.detach().cpu())

        # 8) Linearly ramp allocator weight alpha and combine losses.
        ramp_step = max(0, global_step - allocator_warmup_skip)
        alpha = min(alpha_max, ramp_step / max(allocator_ramp_steps, 1))
        loss = m_loss + alpha * alloc_loss
        loss_info["alpha"] = alpha

        oracle_stack = torch.stack(oracle_per_chunk, dim=0).float()
        loss_info["oracle_mean_k"] = float(oracle_stack.mean().cpu())
        loss_info["oracle_per_chunk_var"] = (
            float(oracle_stack.var(dim=0, unbiased=False).mean().cpu())
            if oracle_stack.size(0) >= 2
            else 0.0
        )

        loss_info["loss"] = float(loss.detach().cpu())
        return {"loss": loss, "loss_info": loss_info}

    @torch.no_grad()
    def generate_from_kv(
        self,
        past_key_values,
        end_idx: int,
        lm_targets: torch.Tensor,
        generate_num: int = 1024,
    ):
        """Greedy decoding conditioned on a precomputed compressed KV representation."""
        lm_target_emb = self.decoder.model.embed_tokens(lm_targets)
        bsz, seq_len, emb_size = lm_target_emb.size()
        assert bsz == 1, f"generate_from_kv supports batch_size=1; got bsz={bsz}"
        expand_lm_token = self.special_tokens[1:2].unsqueeze(0).expand(bsz, 1, emb_size)
        next_inputs_embeds = torch.cat([expand_lm_token, lm_target_emb], dim=1)
        next_position_ids = torch.arange(
            end_idx, end_idx + seq_len + 1, device=lm_target_emb.device
        ).unsqueeze(0)

        eos_id = self.tokenizer.eos_token_id
        use_pe = self.task_config["use_pe"]
        generated_ids = []
        for _ in range(generate_num):
            kwargs = {
                "inputs_embeds": next_inputs_embeds,
                "past_key_values": past_key_values,
                "use_cache": True,
            }
            if use_pe:
                kwargs["position_ids"] = next_position_ids
            out = self.decoder(**kwargs)
            past_key_values = out.past_key_values
            next_token = torch.argmax(out.logits[:, -1], dim=-1)
            token_id = int(next_token.item())
            generated_ids.append(token_id)
            if token_id == eos_id:
                break
            next_inputs_embeds = (
                self.decoder.model.embed_tokens(next_token)
                .unsqueeze(1)
                .to(lm_target_emb.device)
            )
            next_position_ids = next_position_ids[:, -1:] + 1
        return generated_ids

    @torch.no_grad()
    def lm_inference(
        self,
        inputs,
        generate_num: int = 1024,
        truncate_k: int = None,
        epsilon: float = None,
        allocator_threshold: float = None,
    ):
        """Compress context and run greedy generation (adaptive via epsilon or fixed-k)."""
        use_allocator = (
            self.use_allocator
            and self.allocator is not None
            and epsilon is not None
        )
        encoder_past_key_values, end_idx, per_chunk_mem_sizes = self.compress(
            inputs, truncate_k=None if use_allocator else truncate_k
        )

        if use_allocator:
            device = encoder_past_key_values[0][0].device
            B = encoder_past_key_values[0][0].size(0)
            eps_t = torch.full((B,), float(epsilon), device=device)
            compressed_kv = extract_full_kv(encoder_past_key_values)
            _, k_per_chunk_b0 = self.allocator.predict_k(
                compressed_kv,
                per_chunk_mem_sizes,
                eps_t,
                threshold=allocator_threshold,
            )
            encoder_past_key_values = truncate_kv_to_k(
                encoder_past_key_values, k_per_chunk_b0, per_chunk_mem_sizes
            )
            self._last_k_per_chunk = list(k_per_chunk_b0)

        return self.generate_from_kv(
            encoder_past_key_values, end_idx, inputs["lm_targets"], generate_num=generate_num
        )

    @staticmethod
    def concat_past_key_values_by_layer(all_trimmed_past_key_values):
        return concat_past_key_values_by_layer(all_trimmed_past_key_values)


def get_model(model_id, task_config, rank):
    """Instantiate `CompressLLM`, freeze base weights, and attach rank-128 encoder LoRA."""
    task_type = task_config.get("task_type", "Compress")
    if task_type != "Compress":
        raise ValueError(f"Unsupported task_type: {task_type!r}")
    model = CompressLLM(
        model_id,
        mem_size=task_config["mem_size"],
        compress_ratio=task_config["compress_ratio"],
        device_rank=rank,
        task_config=task_config,
    )
    freeze_encoder(model)
    # Attach LoRA to the encoder only; the decoder stays frozen.
    attach_encoder_lora(model.model, r=128)
    return model


__all__ = [
    "K_CHOICES",
    "CompressLLM",
    "ElasticAllocator",
    "LinearLoraLayer",
    "_build_keep_indices",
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
