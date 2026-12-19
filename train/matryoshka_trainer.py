"""Two-stage distributed trainer for MANTA compression and Elastic Allocator training."""
import argparse
import json
import logging
import os
import random
import sys
import time
from collections import defaultdict, deque

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from tqdm import tqdm

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from model import K_CHOICES, get_model, load_adapter, save_adapter
from train.dataloader import get_dataset
from train.utils import count_parameters, get_wsd_scheduler, setup, training_step

_BASE_SEED = int(os.environ.get("MANTA_BASE_SEED", "12345"))

_LOGGED_LOSS_KEYS = (
    "m_loss",
    "alloc_loss",
    "alpha",
    "warmup_phase",
    "eps_mean",
    "L_full_mean",
    "oracle_mean_k",
    "oracle_per_chunk_var",
    "pred_mean_k",
    "oracle_relative",
    "oracle_floor",
)


def _reseed_for_rank(rank: int) -> None:
    """Per-rank reseed so DDP workers draw independent Matryoshka k / epsilon samples."""
    seed = _BASE_SEED + int(rank)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def _configure_logging(work_dir: str, rank: int) -> None:
    """Configure console logging on all ranks and append file logging on rank 0."""
    handlers = [logging.StreamHandler()]
    if rank == 0:
        os.makedirs(work_dir, exist_ok=True)
        handlers.insert(0, logging.FileHandler(os.path.join(work_dir, "train.log"), mode="a"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--work_dir", required=True, help="Experiment directory containing config.json")
    p.add_argument("--port", default="14527", help="Local DDP rendezvous port")
    p.add_argument(
        "--wandb_mode",
        default="disabled",
        choices=["online", "offline", "disabled"],
        help="Weights & Biases logging mode",
    )
    p.add_argument("--wandb_project", default="manta", help="Weights & Biases project name")
    p.add_argument("--wandb_run_name", default=None, help="Optional Weights & Biases run name")
    p.add_argument(
        "--data_mode",
        default=None,
        choices=["sft", "pretrain"],
        help="Training stage (defaults to matryoshka_training_config.data_mode in config.json).",
    )
    return p.parse_args()


def _load_prepare_fn(data_mode: str):
    if data_mode == "pretrain":
        from train.pre_prepare_data import get_examples
        return get_examples
    from train.instruction_prepare_data import get_examples
    return get_examples


def _resolve_stage_configs(config: dict, cli_data_mode):
    mat_cfg = config["matryoshka_training_config"]
    data_mode = cli_data_mode or mat_cfg["data_mode"]
    if data_mode == "pretrain":
        training_config = config["pretrain_training_config"]
        task_config = config["pretrain_task_config"]
    else:
        training_config = config["sft_training_config"]
        task_config = config["sft_task_config"]

    data_config = dict(config["data_config"])
    data_config["model_id"] = training_config["model_id"]
    data_config.setdefault("output_dir", os.path.join(_PROJECT_ROOT, "train", "output"))
    if data_mode == "pretrain":
        data_config.pop("max_context_tokens", None)
    return data_mode, training_config, task_config, mat_cfg, data_config


def _merge_matryoshka_config(task_config: dict, mat_cfg: dict) -> None:
    """Forward Matryoshka and Elastic Allocator settings into `task_config`."""
    defaults = {
        "use_matryoshka": True,
        "matryoshka_ks": [1, 2, 4, 8, 16, task_config["mem_size"]],
        "matryoshka_weights": [2.0, 1.0, 1.0, 1.0, 1.0, 2.0],
        "matryoshka_all_k": True,
        "use_allocator": True,
        "k_choices": list(K_CHOICES),
        "eps_grid": [0.01, 0.05, 0.1, 0.2, 0.3],
        "allocator_warmup_skip": 5000,
        "allocator_ramp_steps": 5000,
        "alpha_max": 1.0,
        "allocator_hidden": 256,
        "allocator_attn_heads": 4,
        "allocator_d_layer_low": 4,
        "allocator_eps_embed_dim": 64,
        "allocator_pos_weight": 2.0,
        "allocator_lr": None,
        "oracle_context_mode": "selfref",
        "oracle_relative_eps": True,
        "oracle_eps_floor": 1e-3,
    }
    for key, default in defaults.items():
        task_config[key] = mat_cfg.get(key, default)


def _ensure_data_cached(args) -> None:
    """Prepare dataset cache once in the parent process before spawning DDP ranks."""
    with open(os.path.join(args.work_dir, "config.json"), "r", encoding="utf-8") as f:
        config = json.load(f)
    data_mode, _, _, _, data_config = _resolve_stage_configs(config, args.data_mode)
    get_examples = _load_prepare_fn(data_mode)
    # Build cache on disk if absent; workers will load the cached .pt without NCCL timeout risk.
    get_examples(**data_config, load_eval=False)


def _train_worker(rank: int, args, world_size: int) -> None:
    _configure_logging(args.work_dir, rank)
    with open(os.path.join(args.work_dir, "config.json"), "r", encoding="utf-8") as f:
        config = json.load(f)

    setup(rank, world_size, args.port)
    torch.cuda.set_device(rank)
    _reseed_for_rank(rank)

    data_mode, training_config, task_config, matryoshka_config, data_config = (
        _resolve_stage_configs(config, args.data_mode)
    )
    config["data_config"] = data_config
    _merge_matryoshka_config(task_config, matryoshka_config)

    if training_config["device_count"] != world_size:
        raise ValueError(
            f"Config device_count={training_config['device_count']} != visible GPUs "
            f"world_size={world_size}. Re-render config with --device_count {world_size}."
        )
    if task_config["use_allocator"] and training_config["batch_size_per_device"] != 1:
        raise ValueError(
            "Elastic Allocator training requires batch_size_per_device=1; "
            f"got {training_config['batch_size_per_device']}."
        )

    stage = int(matryoshka_config["stage"])
    init_adapter_path = matryoshka_config.get("init_adapter_path")
    total_steps_override = matryoshka_config.get("total_steps", None)
    step_offset = int(matryoshka_config.get("ckpt_step_offset", 0))

    wandb_mod = None
    if rank == 0:
        if args.wandb_mode != "disabled":
            import wandb as _wandb

            wandb_mod = _wandb
            wandb_mod.init(
                project=args.wandb_project,
                name=args.wandb_run_name or f"manta_stage{stage}",
                mode=args.wandb_mode,
                config={**config, "stage": stage},
            )
        logging.info(
            f"[MANTA] stage={stage} data_mode={data_mode} init_from={init_adapter_path}"
        )
        logging.info(
            f"[MANTA] use_allocator={task_config['use_allocator']} "
            f"k_choices={task_config['k_choices']} eps_grid={task_config['eps_grid']} "
            f"pos_weight={task_config['allocator_pos_weight']}"
        )

    get_examples = _load_prepare_fn(data_mode)
    train_examples, _ = get_examples(**data_config, load_eval=False)

    total_bs = training_config["total_batch_size"]
    start_ex = step_offset * total_bs
    if step_offset > 0 and start_ex < len(train_examples):
        available = train_examples[start_ex:]
    else:
        if step_offset > 0 and rank == 0:
            logging.warning(
                f"[WARN] ckpt_step_offset={step_offset} exceeds dataset size "
                f"({len(train_examples)}); wrapping to start of dataset"
            )
        available = train_examples

    base_steps = len(available) // total_bs
    training_steps = base_steps if total_steps_override is None else min(base_steps, total_steps_override)
    if training_steps <= 0:
        raise RuntimeError(
            f"No training steps available (examples={len(available)}, total_batch_size={total_bs})."
        )
    train_examples = available[: training_steps * total_bs]
    if rank == 0:
        logging.info(
            f"[INFO] total_examples={len(train_examples)} | training_steps={training_steps} "
            f"| step_offset={step_offset}"
        )

    example_num_per_gpu = len(train_examples) // world_size
    start_index = rank * example_num_per_gpu
    end_index = start_index + example_num_per_gpu
    train_examples = train_examples[start_index:end_index]
    logging.info(f"[INFO] rank{rank} examples[{start_index}:{end_index}]")

    model = get_model(training_config["model_id"], task_config, rank)
    if init_adapter_path and init_adapter_path != "SCRATCH":
        if not os.path.exists(init_adapter_path):
            raise FileNotFoundError(
                f"init_adapter_path does not exist: {init_adapter_path!r} "
                "(set 'SCRATCH' to train from scratch)"
            )
        model = load_adapter(model, save_path_and_name=init_adapter_path, log=(rank == 0))
        if rank == 0:
            logging.info(f"[INFO] loaded init adapter from {init_adapter_path}")
    elif rank == 0:
        logging.info("[INFO] training from scratch (init_adapter_path=SCRATCH)")

    if rank == 0:
        count_parameters(model, config)

    pad_token_id = model.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = model.tokenizer.eos_token_id if model.tokenizer.eos_token_id is not None else 0

    ddp_model = DDP(model, device_ids=[rank], find_unused_parameters=True)
    dataset = get_dataset(
        task_config["task_type"],
        train_examples,
        training_config["batch_size_per_device"],
        pad_token_id=pad_token_id,
    )
    loader = DataLoader(dataset, batch_size=None)

    trainable_params = [p for p in ddp_model.parameters() if p.requires_grad]
    alloc_lr = matryoshka_config.get("allocator_lr", None)
    if alloc_lr is not None:
        alloc_params, rest_params = [], []
        for name, param in ddp_model.named_parameters():
            if not param.requires_grad:
                continue
            (alloc_params if "allocator." in name else rest_params).append(param)
        if rank == 0:
            logging.info(
                f"[INFO] separate allocator LR={float(alloc_lr)} "
                f"(allocator tensors={len(alloc_params)}, encoder tensors={len(rest_params)})"
            )
        optimizer = torch.optim.AdamW(
            [
                {"params": rest_params, "lr": training_config["learning_rate"]},
                {"params": alloc_params, "lr": float(alloc_lr)},
            ],
            betas=(0.9, 0.95),
            weight_decay=0.1,
        )
    else:
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=training_config["learning_rate"],
            betas=(0.9, 0.95),
            weight_decay=0.1,
        )

    lr_warmup = int(training_config.get("lr_warmup_steps", 300))
    scheduler = get_wsd_scheduler(optimizer, training_steps, warmup_steps=lr_warmup)

    accumulation_steps = training_config["gradient_accumulation_steps"]
    step_num = 0
    last_saved_step = -1
    optimizer.zero_grad()
    ddp_model.train()

    info_list = []
    start_time = time.time()
    per_k_loss = defaultdict(lambda: deque(maxlen=50))
    output_dir = os.path.join(args.work_dir, "output")
    os.makedirs(output_dir, exist_ok=True)

    def save():
        nonlocal last_saved_step
        if rank != 0:
            return
        cum_step = step_offset + step_num // accumulation_steps
        with open(os.path.join(output_dir, "instruction_info.json"), "w", encoding="utf-8") as f:
            json.dump(info_list, f, indent=4)
        with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=4)
        save_adapter(
            ddp_model.module,
            save_path_and_name=os.path.join(output_dir, "instruction_adapter.pt"),
        )
        save_adapter(
            ddp_model.module,
            save_path_and_name=os.path.join(
                output_dir, f"instruction_adapter_step{cum_step}.pt"
            ),
        )
        last_saved_step = step_num

    progress_bar = tqdm(total=training_steps * accumulation_steps) if rank == 0 else None

    for inputs in loader:
        step_num += 1
        optimizer_step = step_num % accumulation_steps == 0
        # Keep one stable global_step across every microbatch in an accumulation window.
        global_step = (step_num - 1) // accumulation_steps
        cum_global_step = step_offset + global_step
        ddp_model.module._global_step = cum_global_step

        if optimizer_step:
            loss_info = training_step(ddp_model, inputs, rank, accumulation_steps)
        else:
            with ddp_model.no_sync():
                loss_info = training_step(ddp_model, inputs, rank, accumulation_steps)

        if rank == 0:
            k_sampled = loss_info.get("matryoshka_k")
            m_loss_val = loss_info.get("m_loss", loss_info.get("lm_loss"))
            if k_sampled is not None and k_sampled > 0 and m_loss_val is not None:
                per_k_loss[k_sampled].append(m_loss_val)

            info_list.append(
                {
                    "run_time(hours)": (time.time() - start_time) / 3600,
                    "total_steps": step_offset + training_steps,
                    "steps": step_offset + step_num / accumulation_steps,
                    "training_loss": loss_info,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                }
            )

            if optimizer_step and wandb_mod is not None:
                log_dict = {
                    "run_time(hours)": (time.time() - start_time) / 3600,
                    "steps": step_offset + step_num / accumulation_steps,
                    "lr": optimizer.param_groups[0]["lr"],
                    "lm_loss": loss_info.get("lm_loss"),
                    "matryoshka_k": loss_info.get("matryoshka_k"),
                }
                for key in _LOGGED_LOSS_KEYS:
                    if key in loss_info:
                        log_dict[key] = loss_info[key]
                for key, val in loss_info.items():
                    if key.startswith("m_loss_k"):
                        log_dict[key] = val
                if cum_global_step % 50 == 0:
                    for k, dq in per_k_loss.items():
                        if dq:
                            log_dict[f"lm_loss_k{k}"] = float(np.mean(dq))
                wandb_mod.log(log_dict, step=cum_global_step)

        if optimizer_step:
            torch.nn.utils.clip_grad_norm_(
                trainable_params, training_config["max_grad_norm"]
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if rank == 0 and step_num % (training_config["log_step"] * accumulation_steps) == 0:
            logging.info(info_list[-1])

        save_every = training_config["save_step"] * accumulation_steps
        if save_every > 0 and step_num % save_every == 0:
            save()

        if progress_bar is not None:
            progress_bar.update(1)

    if progress_bar is not None:
        progress_bar.close()
    if step_num > 0 and last_saved_step != step_num:
        save()
    if wandb_mod is not None:
        wandb_mod.finish()


def train(rank: int, args, world_size: int) -> None:
    try:
        _train_worker(rank, args, world_size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    args = parse_args()
    world_size = torch.cuda.device_count()
    assert world_size > 0, "No CUDA GPU visible"
    if world_size > 1:
        _ensure_data_cached(args)
    mp.spawn(train, args=(args, world_size), nprocs=world_size, join=True)
