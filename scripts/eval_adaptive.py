"""Adaptive tolerance-conditioned evaluator for MANTA (Elastic Allocator + optional oracle).

For each eval sample, compress the context ONCE and sweep tolerance epsilon in `--eps_list`:
  - Elastic Allocator branch: call `predict_k(epsilon)` -> truncate compressed KV -> generate.
  - Oracle branch (`--include_oracle`): cache per-chunk per-k decoder LM losses once,
    derive per-chunk oracle allocations for each epsilon -> truncate compressed KV -> generate.

Produces per-epsilon (F1, EM, mean_k_per_chunk, compression_rate) and per-dataset summaries,
plus per-rank JSON files for `scripts/aggregate_tokenf1.py`.
Supports multi-GPU data-parallel execution via `mp.spawn`.
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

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
from model import (
    K_CHOICES,
    compute_oracle_k_per_chunk,
    extract_full_kv,
    get_model,
    load_adapter,
    truncate_kv_to_k,
    truncate_single_chunk_kv,
)

configure_mp_sharing()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--work_dir", required=True)
    p.add_argument("--eval_data_path", required=True)
    p.add_argument("--eval_meta_path", required=True)
    p.add_argument("--num_samples", type=int, default=1000)
    p.add_argument("--idx_offset", type=int, default=0, help="shard offset for cross-host eval")
    p.add_argument("--idx_stride", type=int, default=1, help="shard stride for cross-host eval")
    p.add_argument("--idx_start", type=int, default=-1, help="shard start index (inclusive); -1=disabled")
    p.add_argument("--idx_end", type=int, default=-1, help="shard end index (exclusive); -1=disabled")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_gen", type=int, default=128)
    p.add_argument("--adapter_name", default="instruction_adapter.pt")
    p.add_argument("--output_name", default="pareto_adaptive")
    p.add_argument(
        "--eps_list",
        default="0.01,0.05,0.1,0.2,0.3",
        help="comma-separated tolerance values (epsilon) for the Elastic Allocator",
    )
    # default=None -> predict_k uses the pos_weight-calibrated threshold w/(1+w).
    p.add_argument("--allocator_threshold", type=float, default=None)
    p.add_argument(
        "--include_oracle",
        action="store_true",
        help="also compute per-chunk oracle allocations for each epsilon (slower)",
    )
    p.add_argument(
        "--fidelity_only",
        action="store_true",
        help="skip answer generation; dump only predicted/oracle allocations per chunk",
    )
    p.add_argument(
        "--k_choices",
        default=None,
        help="comma-separated candidate Matryoshka-token counts for oracle search "
        "(defaults to config k_choices or 1,2,4,8,16,32)",
    )
    return p.parse_args()


def _resolve_k_choices(raw_k_choices, config):
    if raw_k_choices is not None:
        return [int(k) for k in raw_k_choices.split(",") if k.strip()]
    task_cfg = config.get("sft_task_config") or config.get("pretrain_task_config", {})
    mat_cfg = config.get("matryoshka_training_config", {})
    return list(task_cfg.get("k_choices", mat_cfg.get("k_choices", K_CHOICES)))


def _make_labels(eps_list, include_oracle: bool):
    labels = []
    for e in eps_list:
        labels.append(f"eps={e}")
        if include_oracle:
            labels.append(f"oracle_eps={e}")
    return labels


def _count_kept(per_chunk_mem_sizes, k_per_chunk) -> int:
    return sum(min(int(k), int(m)) for k, m in zip(k_per_chunk, per_chunk_mem_sizes))


@torch.no_grad()
def eval_sample_multi_eps(
    model,
    inputs,
    eps_list,
    max_gen,
    allocator_threshold,
    include_oracle,
    k_choices,
    fidelity_only=False,
    oracle_relative=True,
    oracle_eps_floor=1e-3,
):
    """Evaluate one sample across all tolerance values in `eps_list`.

    Returns `dict[label] = dict(gen_ids, k_per_chunk, total_kept, total_matryoshka_tokens)`
    where `label` is `eps=X` (Elastic Allocator) and optionally `oracle_eps=X`.
    """
    # 1. Compress once without truncation.
    encoder_past_key_values, end_idx, per_chunk_mem_sizes = model.compress(
        inputs, truncate_k=None
    )
    compressed_kv = extract_full_kv(encoder_past_key_values)
    device = encoder_past_key_values[0][0].device
    total_matryoshka_tokens = sum(per_chunk_mem_sizes)

    # 2. Pre-cache per-chunk per-k LM losses for oracle (deduplicated by effective k).
    losses_per_chunk_per_k = None
    L_full = None
    if include_oracle:
        N_chunks = len(per_chunk_mem_sizes)
        loss_inputs = inputs.get("_oracle_loss_inputs", inputs)
        L_full = model._decoder_lm_loss_for_pkv(
            loss_inputs, encoder_past_key_values, end_idx, reduction="none"
        )
        loss_cache = {tuple(per_chunk_mem_sizes): L_full}
        losses_per_chunk_per_k = []
        for c in range(N_chunks):
            L_ck = {}
            for k in k_choices:
                k_list = list(per_chunk_mem_sizes)
                k_list[c] = min(int(k), int(per_chunk_mem_sizes[c]))
                eff_key = tuple(k_list)
                if eff_key not in loss_cache:
                    pkv = truncate_single_chunk_kv(
                        encoder_past_key_values, per_chunk_mem_sizes, c, k
                    )
                    loss_cache[eff_key] = model._decoder_lm_loss_for_pkv(
                        loss_inputs, pkv, end_idx, reduction="none"
                    )
                L_ck[k] = loss_cache[eff_key]
            losses_per_chunk_per_k.append(L_ck)

    results = {}
    for eps in eps_list:
        eps_t = torch.tensor([float(eps)], device=device)

        # --- Elastic Allocator branch ---
        _, k_pred = model.allocator.predict_k(
            compressed_kv, per_chunk_mem_sizes, eps_t, threshold=allocator_threshold
        )
        pkv_p = truncate_kv_to_k(encoder_past_key_values, k_pred, per_chunk_mem_sizes)
        gen_ids = (
            None
            if fidelity_only
            else model.generate_from_kv(
                pkv_p, end_idx, inputs["lm_targets"], generate_num=max_gen
            )
        )
        results[f"eps={eps}"] = {
            "gen_ids": gen_ids,
            "k_per_chunk": list(k_pred),
            "total_kept": _count_kept(per_chunk_mem_sizes, k_pred),
            "total_matryoshka_tokens": total_matryoshka_tokens,
        }

        # --- Oracle branch ---
        if include_oracle:
            oracle_list = compute_oracle_k_per_chunk(
                losses_per_chunk_per_k,
                L_full,
                eps_t,
                k_choices,
                relative=oracle_relative,
                eps_floor=oracle_eps_floor,
            )
            k_oracle = [int(t[0].item()) for t in oracle_list]
            pkv_o = truncate_kv_to_k(encoder_past_key_values, k_oracle, per_chunk_mem_sizes)
            gen_ids_o = (
                None
                if fidelity_only
                else model.generate_from_kv(
                    pkv_o, end_idx, inputs["lm_targets"], generate_num=max_gen
                )
            )
            results[f"oracle_eps={eps}"] = {
                "gen_ids": gen_ids_o,
                "k_per_chunk": k_oracle,
                "total_kept": _count_kept(per_chunk_mem_sizes, k_oracle),
                "total_matryoshka_tokens": total_matryoshka_tokens,
            }
    return results


def evaluate_worker(rank, args, world_size, idx_list, eps_list, k_choices):
    torch.cuda.set_device(rank)
    labels = _make_labels(eps_list, args.include_oracle)
    out_path = os.path.join(args.work_dir, "output", f"{args.output_name}_rank{rank}.json")
    my_idx = rank_slice(idx_list, rank, world_size)
    if is_rank_complete(out_path, labels, len(my_idx), rank):
        return

    results = {lab: [] for lab in labels}
    if not my_idx:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False)
        return

    training_config, task_config, config = load_eval_config(args.work_dir)
    if k_choices is None:
        k_choices = _resolve_k_choices(args.k_choices, config)

    # Each worker loads the eval dataset itself to avoid pickling large tensor
    # lists through mp.spawn args (which can exhaust vm.max_map_count).
    eval_examples = torch.load(args.eval_data_path)
    with open(args.eval_meta_path, encoding="utf-8") as f:
        eval_meta = json.load(f)

    my_ex = [eval_examples[i] for i in my_idx]
    my_meta = [eval_meta[i] for i in my_idx]
    print(f"[GPU {rank}] {len(my_ex)} samples")

    model = get_model(training_config["model_id"], task_config, rank)
    adapter_path = os.path.join(args.work_dir, "output", args.adapter_name)
    model = load_adapter(model, save_path_and_name=adapter_path)
    model.eval()
    assert getattr(model, "allocator", None) is not None, (
        "Model has no Elastic Allocator — was it trained with use_allocator=True?"
    )

    tokenizer = model.tokenizer
    mat_config = config.get("matryoshka_training_config", {})
    oracle_relative = bool(
        task_config.get("oracle_relative_eps", mat_config.get("oracle_relative_eps", True))
    )
    oracle_eps_floor = float(
        task_config.get("oracle_eps_floor", mat_config.get("oracle_eps_floor", 1e-3))
    )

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
        if args.include_oracle and task_config.get("is_sft", False):
            # Build answer-supervised targets for the oracle loss cache,
            # matching the training-time oracle semantics.
            ans_ids = tokenizer(meta["answers"][0], add_special_tokens=False)["input_ids"]
            if tokenizer.eos_token_id is not None:
                ans_ids = ans_ids + [tokenizer.eos_token_id]
            prompt = ex["lm_targets"]
            ext = torch.cat([prompt, torch.tensor(ans_ids, dtype=prompt.dtype)], dim=0)
            tgt = ext[1:].clone()
            tgt[: prompt.numel() - 1] = -100
            inputs["_oracle_loss_inputs"] = {
                "input_ids": inputs["input_ids"],
                "lm_targets": ext.unsqueeze(0).to(f"cuda:{rank}"),
                "instruction_target": tgt.unsqueeze(0).to(f"cuda:{rank}"),
            }

        per_eps = eval_sample_multi_eps(
            model,
            inputs,
            eps_list,
            args.max_gen,
            args.allocator_threshold,
            args.include_oracle,
            k_choices,
            fidelity_only=args.fidelity_only,
            oracle_relative=oracle_relative,
            oracle_eps_floor=oracle_eps_floor,
        )

        for lab in labels:
            r = per_eps[lab]
            if r["gen_ids"] is None:
                gen_text, best_f1, best_em = "", None, None
            else:
                gen_text = tokenizer.decode(r["gen_ids"], skip_special_tokens=True).strip()
                best_f1 = max(token_f1(gen_text, ans) for ans in meta["answers"])
                best_em = max(exact_match(gen_text, ans) for ans in meta["answers"])
            results[lab].append(
                {
                    "id": meta["id"],
                    "dataset": meta["dataset"],
                    "f1": best_f1,
                    "em": best_em,
                    "generated": gen_text,
                    "k_per_chunk": r["k_per_chunk"],
                    "total_kept": r["total_kept"],
                    "total_matryoshka_tokens": r["total_matryoshka_tokens"],
                    "compression_rate": r["total_kept"] / max(1, r["total_matryoshka_tokens"]),
                    "mean_k_per_chunk": r["total_kept"] / max(1, len(r["k_per_chunk"])),
                }
            )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False)
    print(f"[GPU {rank}] saved {out_path}")


def _summarize(rs):
    f1s = np.array([r["f1"] for r in rs if r["f1"] is not None])
    ems = np.array([r["em"] for r in rs if r["em"] is not None])
    kpc = np.array([r["mean_k_per_chunk"] for r in rs])
    cps = np.array([r["compression_rate"] for r in rs])
    within = [np.std(r["k_per_chunk"]) for r in rs if len(r["k_per_chunk"]) > 1]
    return {
        "n": len(rs),
        "f1": (float(f1s.mean()) if len(f1s) else None),
        "em": (float(ems.mean()) if len(ems) else None),
        "mean_k_per_chunk": float(kpc.mean()),
        "compression_rate": float(cps.mean()),
        "within_sample_k_std": float(np.mean(within)) if within else 0.0,
    }


def main():
    args = parse_args()
    world_size = torch.cuda.device_count()
    assert world_size > 0, "No CUDA GPU visible"
    print(f"[INFO] world_size={world_size}")

    _, _, config = load_eval_config(args.work_dir)
    eps_list = [float(e) for e in args.eps_list.split(",") if e.strip()]
    k_choices = _resolve_k_choices(args.k_choices, config)
    print(f"[INFO] epsilon sweep: {eps_list}")
    print(
        f"[INFO] include_oracle = {args.include_oracle}  (k_choices={k_choices})"
        if args.include_oracle
        else "[INFO] include_oracle = False"
    )

    with open(args.eval_meta_path, encoding="utf-8") as f:
        eval_meta = json.load(f)
    n_total = len(eval_meta)
    print(f"[INFO] {n_total} total samples")

    idx_list, _ = select_eval_indices(
        n_total,
        args.num_samples,
        args.seed,
        args.idx_start,
        args.idx_end,
        args.idx_offset,
        args.idx_stride,
    )
    print(f"[INFO] evaluating {len(idx_list)} samples")

    t0 = time.time()
    if world_size == 1:
        evaluate_worker(0, args, 1, idx_list, eps_list, k_choices)
    else:
        mp.spawn(
            evaluate_worker,
            args=(args, world_size, idx_list, eps_list, k_choices),
            nprocs=world_size,
            join=True,
        )
    elapsed_min = (time.time() - t0) / 60
    print(f"[INFO] eval done in {elapsed_min:.1f} min")

    cleanup_stale_rank_files(args.work_dir, args.output_name, world_size)

    labels = _make_labels(eps_list, args.include_oracle)
    merged = {lab: [] for lab in labels}
    for rank in range(world_size):
        path = os.path.join(args.work_dir, "output", f"{args.output_name}_rank{rank}.json")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for lab in labels:
            merged[lab].extend(data.get(lab, []))

    summary = {
        "args": vars(args),
        "elapsed_min": elapsed_min,
        "per_label": {},
        "per_label_per_dataset": {},
    }
    print("\n" + "=" * 92)
    print(
        f"{'label':>16} {'N':>6} {'F1(micro)':>10} {'EM(micro)':>10} "
        f"{'mean_k':>8} {'comp_rate':>10} {'k_std':>8}"
    )
    print("-" * 92)
    for lab in labels:
        rs = merged[lab]
        if not rs:
            continue
        row = _summarize(rs)
        summary["per_label"][lab] = row
        f1_str = "     n/a " if row["f1"] is None else f"{row['f1']:>10.4f}"
        em_str = "     n/a " if row["em"] is None else f"{row['em']:>10.4f}"
        print(
            f"{lab:>16} {row['n']:>6} {f1_str} {em_str} "
            f"{row['mean_k_per_chunk']:>8.2f} {row['compression_rate']:>10.4f} "
            f"{row['within_sample_k_std']:>8.2f}"
        )
        per_ds = defaultdict(list)
        for r in rs:
            per_ds[r["dataset"]].append(r)
        summary["per_label_per_dataset"][lab] = {
            ds: _summarize(rs_ds) for ds, rs_ds in per_ds.items()
        }
    print("=" * 92)

    out_summary = os.path.join(args.work_dir, "output", f"{args.output_name}_summary.json")
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[INFO] saved {out_summary}")

    pts = {"allocator": [], "oracle": []}
    for e in eps_list:
        for bucket, key in (("allocator", f"eps={e}"), ("oracle", f"oracle_eps={e}")):
            row = summary["per_label"].get(key)
            if row:
                pts[bucket].append(
                    {
                        "eps": e,
                        "mean_k": row["mean_k_per_chunk"],
                        "f1": row["f1"],
                        "em": row["em"],
                        "compression_rate": row["compression_rate"],
                    }
                )
    pareto_path = os.path.join(args.work_dir, "output", f"{args.output_name}_pareto_points.json")
    with open(pareto_path, "w", encoding="utf-8") as f:
        json.dump(pts, f, indent=2)
    print(f"[INFO] saved {pareto_path}")

    if args.include_oracle:
        print("\n[INFO] Elastic Allocator vs Oracle gap (F1):")
        for e in eps_list:
            kp = summary["per_label"].get(f"eps={e}")
            oc = summary["per_label"].get(f"oracle_eps={e}")
            if kp and oc and kp["f1"] is not None and oc["f1"] is not None:
                print(
                    f"  eps={e:>5}  oracle F1={oc['f1']:.4f}  pred F1={kp['f1']:.4f}  "
                    f"gap={oc['f1'] - kp['f1']:+.4f}  "
                    f"(oracle mean_k={oc['mean_k_per_chunk']:.2f}, "
                    f"pred mean_k={kp['mean_k_per_chunk']:.2f})"
                )
            elif kp and oc:
                print(
                    f"  eps={e:>5}  (fidelity_only: no F1)  "
                    f"oracle mean_k={oc['mean_k_per_chunk']:.2f}, "
                    f"pred mean_k={kp['mean_k_per_chunk']:.2f}"
                )


if __name__ == "__main__":
    main()
