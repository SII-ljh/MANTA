"""Fixed-k Matryoshka-token sweep evaluation for MANTA.

For each sample in a (possibly subsampled) eval set, compress the context ONCE,
sweep Matryoshka-token counts k in `--ks`, generate answers, and compute
SQuAD-normalized token-F1 / EM against reference answers. Splits samples across
visible GPUs via `mp.spawn` and saves per-rank JSON files plus a summary.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.multiprocessing as mp
from tqdm import tqdm

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_SCRIPTS_DIR)
for _p in (_REPO_ROOT, _SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_utils import (
    cleanup_stale_rank_files,
    configure_mp_sharing,
    exact_match,
    is_rank_complete,
    load_eval_config,
    rank_slice,
    select_eval_indices,
    token_f1,
)
from model import get_model, load_adapter, truncate_kv_to_k

configure_mp_sharing()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--work_dir",
        required=True,
        help="Path to experiment dir containing output/config.json + output/instruction_adapter.pt",
    )
    p.add_argument("--eval_data_path", required=True, help="qa_eval.pt path (eval examples)")
    p.add_argument("--eval_meta_path", required=True, help="qa_eval_meta.json path (reference answers)")
    p.add_argument(
        "--ks",
        type=str,
        default="1,2,4,8,16,32",
        help="Comma-separated Matryoshka-token counts k to sweep",
    )
    p.add_argument(
        "--num_samples",
        type=int,
        default=1000,
        help="Number of samples to evaluate (<=0 = all)",
    )
    p.add_argument("--idx_offset", type=int, default=0, help="shard offset for cross-host eval")
    p.add_argument("--idx_stride", type=int, default=1, help="shard stride for cross-host eval")
    p.add_argument("--idx_start", type=int, default=-1, help="shard start index (inclusive); -1=disabled")
    p.add_argument("--idx_end", type=int, default=-1, help="shard end index (exclusive); -1=disabled")
    p.add_argument("--seed", type=int, default=42, help="Subset selection seed")
    p.add_argument("--max_gen", type=int, default=128)
    p.add_argument("--adapter_name", type=str, default="instruction_adapter.pt")
    p.add_argument("--output_name", type=str, default="k_sweep_results")
    return p.parse_args()


def evaluate_worker(rank, args, world_size, idx_list, ks):
    torch.cuda.set_device(rank)
    out_path = os.path.join(args.work_dir, "output", f"{args.output_name}_rank{rank}.json")
    my_idx = rank_slice(idx_list, rank, world_size)
    if is_rank_complete(out_path, ks, len(my_idx), rank):
        return

    results = {k: [] for k in ks}
    if not my_idx:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False)
        return

    training_config, task_config, _ = load_eval_config(args.work_dir)

    # Each worker loads the eval dataset itself to avoid pickling large tensor
    # lists through mp.spawn args (which can exhaust vm.max_map_count).
    eval_examples = torch.load(args.eval_data_path)
    with open(args.eval_meta_path, encoding="utf-8") as f:
        eval_meta = json.load(f)

    my_ex = [eval_examples[i] for i in my_idx]
    my_meta = [eval_meta[i] for i in my_idx]
    print(f"[GPU {rank}] {len(my_ex)} samples x {len(ks)} k values")

    model = get_model(training_config["model_id"], task_config, rank)
    adapter_path = os.path.join(args.work_dir, "output", args.adapter_name)
    model = load_adapter(model, save_path_and_name=adapter_path)
    model.eval()
    tokenizer = model.tokenizer

    with torch.no_grad():
        for ex, meta in tqdm(
            zip(my_ex, my_meta),
            total=len(my_ex),
            desc=f"GPU{rank}",
            disable=(rank != 0),
        ):
            inputs = {
                "input_ids": ex["input_ids"].unsqueeze(0).to(f"cuda:{rank}"),
                "lm_targets": ex["lm_targets"].unsqueeze(0).to(f"cuda:{rank}"),
            }
            # Compress once at full allocation, then slice KV prefixes for every k.
            full_pkv, end_idx, per_chunk_mem_sizes = model.compress(inputs, truncate_k=None)
            for k in ks:
                pkv_k = truncate_kv_to_k(full_pkv, int(k), per_chunk_mem_sizes)
                gen_ids = model.generate_from_kv(
                    pkv_k, end_idx, inputs["lm_targets"], generate_num=args.max_gen
                )
                gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                best_f1 = max(token_f1(gen_text, ans) for ans in meta["answers"])
                best_em = max(exact_match(gen_text, ans) for ans in meta["answers"])
                results[k].append(
                    {
                        "id": meta["id"],
                        "dataset": meta["dataset"],
                        "f1": best_f1,
                        "em": best_em,
                        "generated": gen_text,
                    }
                )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False)
    print(f"[GPU {rank}] saved {out_path}")


def main():
    args = parse_args()
    world_size = torch.cuda.device_count()
    assert world_size > 0, "No CUDA GPU visible"
    print(f"[INFO] world_size={world_size}")

    with open(args.eval_meta_path, encoding="utf-8") as f:
        eval_meta = json.load(f)
    n_total = len(eval_meta)
    print(f"[INFO] {n_total} samples total")

    idx_list, subsampled = select_eval_indices(
        n_total,
        args.num_samples,
        args.seed,
        args.idx_start,
        args.idx_end,
        args.idx_offset,
        args.idx_stride,
    )
    if subsampled:
        print(f"[INFO] subsampled to {len(idx_list)} samples (seed={args.seed})")
        sel_path = os.path.join(args.work_dir, "output", f"{args.output_name}_selected_ids.json")
        with open(sel_path, "w", encoding="utf-8") as f:
            json.dump([eval_meta[i]["id"] for i in idx_list], f)

    ks = [int(k) for k in args.ks.split(",") if k.strip()]
    print(f"[INFO] k values: {ks}")
    print(f"[INFO] evaluating {len(idx_list)} samples")

    t0 = time.time()
    if world_size == 1:
        evaluate_worker(0, args, 1, idx_list, ks)
    else:
        mp.spawn(evaluate_worker, args=(args, world_size, idx_list, ks), nprocs=world_size, join=True)
    print(f"[INFO] eval done in {(time.time() - t0) / 60:.1f} min")

    cleanup_stale_rank_files(args.work_dir, args.output_name, world_size)

    merged = {k: [] for k in ks}
    for rank in range(world_size):
        path = os.path.join(args.work_dir, "output", f"{args.output_name}_rank{rank}.json")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for k in ks:
            merged[k].extend(data[str(k)])

    summary = {"overall": {}, "per_dataset_per_k": {}}
    print("\n" + "=" * 60)
    print(f"{'k':>4} {'N':>6} {'F1(micro)':>10} {'EM(micro)':>10}")
    print("-" * 60)
    for k in ks:
        rs = merged[k]
        f1s = [r["f1"] for r in rs]
        ems = [r["em"] for r in rs]
        summary["overall"][k] = {
            "f1": float(np.mean(f1s)) if f1s else 0.0,
            "em": float(np.mean(ems)) if ems else 0.0,
            "count": len(rs),
        }
        print(
            f"{k:>4} {len(rs):>6} "
            f"{summary['overall'][k]['f1']:>10.4f} {summary['overall'][k]['em']:>10.4f}"
        )
        ds_metrics = {}
        for r in rs:
            ds = r.get("dataset", "?")
            ds_metrics.setdefault(ds, {"f1": [], "em": [], "count": 0})
            ds_metrics[ds]["f1"].append(r["f1"])
            ds_metrics[ds]["em"].append(r["em"])
            ds_metrics[ds]["count"] += 1
        summary["per_dataset_per_k"][k] = {
            ds: {"f1": float(np.mean(m["f1"])), "em": float(np.mean(m["em"])), "n": m["count"]}
            for ds, m in ds_metrics.items()
        }
    print("=" * 60)

    out_summary = os.path.join(args.work_dir, "output", f"{args.output_name}_summary.json")
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[INFO] saved {out_summary}")


if __name__ == "__main__":
    main()
