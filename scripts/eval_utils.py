"""Shared metrics, sharding, and resume helpers for MANTA evaluation scripts."""
import glob
import json
import os
import random
import re
import string
from collections import Counter

import torch.multiprocessing as mp

IID_PREFIX = ("SQuAD", "NewsQA", "TriviaQA", "SearchQA", "HotpotQA", "NaturalQuestions")

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_RANK_FILE_RE = re.compile(r"_rank(\d+)\.json$")


def is_iid(dataset_name: str) -> bool:
    """Return True if `dataset_name` belongs to the six MRQA in-domain splits."""
    return any(dataset_name.startswith(p) for p in IID_PREFIX)


def normalize_answer(s: str) -> str:
    """Apply SQuAD normalization (lowercase, strip articles/punctuation/extra spaces)."""
    s = s.lower().strip()
    s = _ARTICLES_RE.sub(" ", s)
    s = s.translate(_PUNCT_TABLE)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    """Compute SQuAD-normalized bag-of-tokens F1."""
    pred_tokens = normalize_answer(pred).split()
    gold_tokens = normalize_answer(gold).split()
    if not gold_tokens:
        return float(not pred_tokens)
    if not pred_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    nc = sum(common.values())
    if nc == 0:
        return 0.0
    p = nc / len(pred_tokens)
    r = nc / len(gold_tokens)
    return 2 * p * r / (p + r)


def exact_match(pred: str, gold: str) -> float:
    """Compute SQuAD-normalized exact match."""
    return float(normalize_answer(pred) == normalize_answer(gold))


def configure_mp_sharing() -> None:
    """Configure PyTorch multiprocessing tensor sharing strategy."""
    try:
        mp.set_sharing_strategy("file_descriptor")
    except (RuntimeError, AssertionError):
        mp.set_sharing_strategy("file_system")


def load_eval_config(work_dir: str):
    """Load `(training_config, task_config, full_config)` from `<work_dir>/output/config.json`."""
    with open(os.path.join(work_dir, "output", "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    if "sft_training_config" in config and "sft_task_config" in config:
        return config["sft_training_config"], config["sft_task_config"], config
    return config["pretrain_training_config"], config["pretrain_task_config"], config


def select_eval_indices(
    n_total: int,
    num_samples: int,
    seed: int,
    idx_start: int = -1,
    idx_end: int = -1,
    idx_offset: int = 0,
    idx_stride: int = 1,
):
    """Build deterministic (optionally subsampled and sharded) evaluation indices."""
    subsampled = 0 < num_samples < n_total
    if subsampled:
        idx_list = sorted(random.Random(seed).sample(range(n_total), num_samples))
    else:
        idx_list = list(range(n_total))

    if idx_start >= 0 or idx_end >= 0:
        start = idx_start if idx_start >= 0 else None
        end = idx_end if idx_end >= 0 else None
        idx_list = idx_list[start:end]
        print(f"[INFO] sharded range: [{start}, {end}) -> {len(idx_list)} samples")
    elif idx_stride > 1:
        idx_list = idx_list[idx_offset::idx_stride]
        print(f"[INFO] sharded: off={idx_offset} stride={idx_stride} -> {len(idx_list)} samples")
    return idx_list, subsampled


def rank_slice(idx_list, rank: int, world_size: int):
    """Partition `idx_list` contiguously across `world_size` workers."""
    total = len(idx_list)
    per_gpu = total // world_size
    start = rank * per_gpu
    end = start + per_gpu if rank < world_size - 1 else total
    return idx_list[start:end]


def is_rank_complete(out_path: str, expected_keys, expected_count: int, rank: int) -> bool:
    """Return True when RANK_RESUME=1 and `out_path` already holds all expected results."""
    if os.environ.get("RANK_RESUME") != "1" or not os.path.exists(out_path):
        return False
    try:
        with open(out_path, encoding="utf-8") as f:
            data = json.load(f)
        if all(len(data.get(str(k), [])) == expected_count for k in expected_keys):
            print(f"[GPU {rank}] RANK_RESUME: {out_path} complete ({expected_count} samples) — skip")
            return True
        print(f"[GPU {rank}] RANK_RESUME: {out_path} incomplete — regenerating")
    except Exception:
        print(f"[GPU {rank}] RANK_RESUME: {out_path} unreadable — regenerating")
    return False


def cleanup_stale_rank_files(work_dir: str, output_name: str, world_size: int) -> None:
    """Remove leftover `*_rank{r}.json` files with `r >= world_size` from prior larger runs."""
    pattern = os.path.join(work_dir, "output", f"{output_name}_rank*.json")
    for path in glob.glob(pattern):
        m = _RANK_FILE_RE.search(os.path.basename(path))
        if m and int(m.group(1)) >= world_size:
            os.remove(path)
