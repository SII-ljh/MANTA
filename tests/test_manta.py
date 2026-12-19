"""Lightweight CPU unit tests for core MANTA modules, dataloaders, and utilities."""
import json
import os
import sys
import tempfile

import torch
from torch import nn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
for _p in (REPO_ROOT, SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from aggregate_tokenf1 import aggregate_sources
from eval_utils import (
    cleanup_stale_rank_files,
    exact_match,
    is_iid,
    is_rank_complete,
    load_eval_config,
    normalize_answer,
    rank_slice,
    select_eval_indices,
    token_f1,
)
from model import (
    ElasticAllocator,
    LinearLoraLayer,
    allocator_loss,
    attach_encoder_lora,
    compute_oracle_k_per_chunk,
    concat_past_key_values_by_layer,
    extract_full_kv,
    load_adapter,
    monotone_keep_logprob,
    oracle_to_keep_labels,
    save_adapter,
    truncate_kv_to_k,
    truncate_single_chunk_kv,
)
from render_config import parse_args as parse_render_args
from render_config import render_config
from train.dataloader import LABEL_IGNORE, get_dataset
from train.instruction_prepare_data import _sample_count_key, get_ids
from train.pre_prepare_data import tokenize_long_texts


def test_lora_layer_and_attachment():
    w = torch.randn(16, 8)
    b = torch.randn(16)
    x = torch.randn(2, 5, 8)

    # Bias-free (Llama-3)
    layer = LinearLoraLayer(8, 16, r=4, weight=w.clone())
    assert layer.bias is None
    assert not layer.weight.requires_grad
    assert layer.lora_A.requires_grad and layer.lora_B.requires_grad
    torch.testing.assert_close(layer(x), torch.nn.functional.linear(x, w))

    # With frozen bias (Qwen2 / Qwen2.5)
    layer_b = LinearLoraLayer(8, 16, r=4, weight=w.clone(), bias=b.clone())
    assert layer_b.bias is not None and not layer_b.bias.requires_grad
    torch.testing.assert_close(layer_b(x), torch.nn.functional.linear(x, w, b))

    # Default weight=None initializes finite weights
    default_layer = LinearLoraLayer(8, 16, r=4)
    assert torch.isfinite(default_layer(x)).all()

    # attach_encoder_lora wraps only q_proj and v_proj and preserves bias
    block = nn.Module()
    block.q_proj = nn.Linear(8, 16, bias=True)
    block.k_proj = nn.Linear(8, 16, bias=True)
    block.v_proj = nn.Linear(8, 16, bias=False)
    ref_q = block.q_proj(x)
    ref_v = block.v_proj(x)
    attach_encoder_lora(block, r=4)
    assert isinstance(block.q_proj, LinearLoraLayer) and block.q_proj.bias is not None
    assert isinstance(block.k_proj, nn.Linear)
    assert isinstance(block.v_proj, LinearLoraLayer) and block.v_proj.bias is None
    torch.testing.assert_close(block.q_proj(x), ref_q)
    torch.testing.assert_close(block.v_proj(x), ref_v)


def test_monotone_keep_and_allocator():
    logits = torch.randn(2, 8, requires_grad=True)
    log_p, log1m_p = monotone_keep_logprob(logits)
    assert (log_p[:, 1:] <= log_p[:, :-1] + 1e-6).all()
    torch.testing.assert_close(
        log_p.exp() + log1m_p.exp(), torch.ones_like(log_p), atol=1e-5, rtol=1e-5
    )
    (log_p.sum() + log1m_p.sum()).backward()
    assert torch.isfinite(logits.grad).all()

    alloc = ElasticAllocator(
        num_layers=2, d_kv=16, d_layer_low=2, max_tokens=8, d_hidden=16, attn_heads=2
    )
    kv = torch.randn(1, 2, 2, 10, 16)  # 2 chunks: 8 and 2 Matryoshka tokens
    eps = torch.tensor([0.1])
    ks, ks_b0 = alloc.predict_k(kv, [8, 2], eps, min_k=4)
    assert len(ks) == 2 and len(ks_b0) == 2
    assert 4 <= ks_b0[0] <= 8
    assert ks_b0[1] <= 2  # never exceeds chunk size m_c

    # logits_to_k matches predict_k identically
    logit_list = alloc(kv, [8, 2], eps)
    ks2, ks2_b0 = alloc.logits_to_k(logit_list, min_k=4)
    assert ks == ks2 and ks_b0 == ks2_b0

    # Chunk exceeding max_tokens raises ValueError
    try:
        alloc(torch.randn(1, 2, 2, 9, 16), [9], eps)
        raise AssertionError("expected ValueError for m_c > max_tokens")
    except ValueError:
        pass


def test_kv_truncation_oracle_and_checkpoint():
    B, L, NH, M, HD = 1, 2, 2, 6, 4
    pkv = tuple((torch.randn(B, NH, M, HD), torch.randn(B, NH, M, HD)) for _ in range(L))
    full = extract_full_kv(pkv)
    assert full.shape == (B, L, 2, M, NH * HD)

    # No-op fast path returns the same object without copying
    assert truncate_kv_to_k(pkv, 4, [4, 2]) is pkv

    t_uniform = truncate_kv_to_k(pkv, 2, [4, 2])
    assert t_uniform[0][0].shape == (B, NH, 4, HD)  # 2 + 2

    t_single = truncate_single_chunk_kv(pkv, [4, 2], target_chunk=0, k=1)
    assert t_single[0][0].shape == (B, NH, 3, HD)  # 1 + 2

    # Concatenation of 1 chunk returns unchanged tuple
    assert concat_past_key_values_by_layer([pkv]) is pkv

    L_full = torch.tensor([1.0])
    losses = [{1: torch.tensor([1.5]), 2: torch.tensor([1.05]), 4: torch.tensor([1.0])}]
    oracle = compute_oracle_k_per_chunk(losses, L_full, torch.tensor([0.1]), [1, 2, 4], relative=True)
    assert oracle[0].item() == 2

    labels = oracle_to_keep_labels(torch.tensor([2]), max_tokens=4)
    torch.testing.assert_close(labels, torch.tensor([[1.0, 1.0, 0.0, 0.0]]))

    alloc = ElasticAllocator(
        num_layers=L, d_kv=NH * HD, d_layer_low=2, max_tokens=4, d_hidden=16, attn_heads=2
    )
    logits = alloc(full, [4, 2], torch.tensor([0.1]))
    loss = allocator_loss(logits, [4, 2], [torch.tensor([2]), torch.tensor([1])])
    loss.backward()
    assert torch.isfinite(loss)

    # Atomic save_adapter + strict load_adapter validation
    with tempfile.TemporaryDirectory() as td:
        ckpt = os.path.join(td, "adapter.pt")
        save_adapter(alloc, ckpt)
        load_adapter(alloc, ckpt)

        bad_ckpt = os.path.join(td, "bad.pt")
        torch.save({"module.unexpected_key": torch.zeros(2)}, bad_ckpt)
        try:
            load_adapter(alloc, bad_ckpt)
            raise AssertionError("expected RuntimeError on mismatched adapter keys")
        except RuntimeError:
            pass


def test_unified_dataloader():
    # Pretrain format (including legacy ae_target ignored cleanly)
    pre_ex = [
        {"inputs": torch.tensor([1, 2, 3]), "lm_target": torch.tensor([4, 5]), "ae_target": torch.tensor([1])},
        {"inputs": torch.tensor([6, 7]), "lm_target": torch.tensor([8, 9, 10])},
    ]
    batches = list(get_dataset("Compress", pre_ex, batch_size=2, pad_token_id=99))
    assert len(batches) == 1
    assert set(batches[0].keys()) == {"input_ids", "lm_targets"}
    assert batches[0]["input_ids"][1, -1].item() == 99

    # SFT format
    sft_ex = [
        {
            "input_ids": torch.tensor([1, 2]),
            "lm_targets": torch.tensor([3, 4, 5]),
            "instruction_target": torch.tensor([-100, 5]),
        },
        {
            "input_ids": torch.tensor([6, 7, 8]),
            "lm_targets": torch.tensor([9, 10]),
            "instruction_target": torch.tensor([10]),
        },
    ]
    sft_batches = list(get_dataset("Compress", sft_ex, batch_size=2, pad_token_id=77))
    assert len(sft_batches) == 1
    # Sorted descending by input_ids length: row 0 has input len 3 (inst len 1), row 1 has input len 2 (inst len 2).
    assert sft_batches[0]["input_ids"][1, -1].item() == 77
    assert sft_batches[0]["instruction_target"][0, -1].item() == LABEL_IGNORE

    # Empty dataset yields nothing without crashing
    assert list(get_dataset("Compress", [], batch_size=1)) == []


def test_eval_utils_and_prepare_helpers():
    assert normalize_answer("The quick, brown fox!") == "quick brown fox"
    assert token_f1("the cat", "a cat") == 1.0
    assert exact_match("The Cat.", "cat") == 1.0
    assert is_iid("SQuAD") and not is_iid("BioASQ")

    idx, sub = select_eval_indices(100, 10, seed=42)
    assert sub and len(idx) == 10 and idx == sorted(idx)
    assert rank_slice(idx, 0, 2) + rank_slice(idx, 1, 2) == idx
    idx_tail, _ = select_eval_indices(20, 0, seed=42, idx_start=15)
    assert idx_tail == [15, 16, 17, 18, 19]

    assert _sample_count_key("mrqa_train_Llama_320000samples_instruction.pt") > _sample_count_key(
        "mrqa_train_Llama_9000samples_instruction.pt"
    )

    class _DummyTokenizer:
        bos_token_id = None
        eos_token_id = 2

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) % 50 + 3 for c in text]}

    tok_ex = get_ids(
        [{"context": "hello world", "question": "what?", "answers": ["world"]}],
        _DummyTokenizer(),
        split="train",
        max_context_tokens=6,
    )
    assert tok_ex[0]["input_ids"][0].item() == 2  # fell back to eos_token_id
    assert tok_ex[0]["input_ids"].numel() == 6

    # Long book-length text (like PG-19) chunks cleanly into multiple min_len..max_len segments.
    book = "a" * 250
    pre_chunks = tokenize_long_texts([book], _DummyTokenizer(), samples_num=2, min_len=20, max_len=50)
    assert len(pre_chunks) == 5  # 250 / 50 = 5 segments
    assert all(20 <= (e["inputs"].numel() - 1 + e["lm_target"].numel() - 1) <= 50 for e in pre_chunks)

    with tempfile.TemporaryDirectory() as td:
        for stage_file in ("manta_1b_stage1.json", "manta_1b_stage2.json"):
            wdir = os.path.join(td, stage_file)
            out = render_config(
                parse_render_args(
                    [
                        "--template",
                        os.path.join(REPO_ROOT, "configs", stage_file),
                        "--work_dir",
                        wdir,
                        "--device_count",
                        "2",
                        "--total_steps",
                        "10",
                        "--set",
                        "matryoshka_training_config.eps_grid=[0.05, 0.1]",
                    ]
                )
            )
            with open(out, encoding="utf-8") as f:
                cfg = json.load(f)
            assert cfg["matryoshka_training_config"]["eps_grid"] == [0.05, 0.1]
            with open(os.path.join(wdir, "output", "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            tcfg, task_cfg, _ = load_eval_config(wdir)
            assert tcfg["device_count"] == 2 and tcfg["gradient_accumulation_steps"] == 8
            assert task_cfg["mem_size"] == 32

        # Explicit gradient_accumulation_steps keeps total_batch_size consistent
        wdir_acc = os.path.join(td, "accum")
        out_acc = render_config(
            parse_render_args(
                [
                    "--template",
                    os.path.join(REPO_ROOT, "configs", "manta_1b_stage1.json"),
                    "--work_dir",
                    wdir_acc,
                    "--device_count",
                    "2",
                    "--set",
                    "pretrain_training_config.gradient_accumulation_steps=4",
                ]
            )
        )
        with open(out_acc, encoding="utf-8") as f:
            cfg_acc = json.load(f)
        assert cfg_acc["pretrain_training_config"]["total_batch_size"] == 8

        # RANK_RESUME & stale rank cleanup + duplicate-id detection
        os.makedirs(os.path.join(td, "eval_work", "output"), exist_ok=True)
        for r in (0, 1, 2):
            p = os.path.join(td, "eval_work", "output", f"ks_rank{r}.json")
            with open(p, "w", encoding="utf-8") as f:
                json.dump({"1": [{"id": r, "dataset": "SQuAD", "f1": 1.0, "em": 1.0}]}, f)
        cleanup_stale_rank_files(os.path.join(td, "eval_work"), "ks", world_size=2)
        assert os.path.exists(os.path.join(td, "eval_work", "output", "ks_rank1.json"))
        assert not os.path.exists(os.path.join(td, "eval_work", "output", "ks_rank2.json"))

        # Duplicate sample id across rank files raises ValueError
        dup_path = os.path.join(td, "eval_work", "output", "ks_rank1.json")
        with open(dup_path, "w", encoding="utf-8") as f:
            json.dump({"1": [{"id": 0, "dataset": "SQuAD", "f1": 1.0, "em": 1.0}]}, f)
        try:
            aggregate_sources([f"t={os.path.join(td, 'eval_work', 'output', 'ks_rank*.json')}"])
            raise AssertionError("expected ValueError on duplicate sample id")
        except ValueError:
            pass

        os.environ["RANK_RESUME"] = "1"
        try:
            r0 = os.path.join(td, "eval_work", "output", "ks_rank0.json")
            assert is_rank_complete(r0, [1], 1, rank=0)
            assert not is_rank_complete(r0, [1], 2, rank=0)
        finally:
            os.environ.pop("RANK_RESUME", None)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"[PASS] {name}")
    print("All CPU unit tests passed.")
