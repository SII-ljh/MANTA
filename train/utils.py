"""Training utilities for MANTA distributed optimization and logging."""
import logging
import os

import torch.distributed as dist
from torch.optim.lr_scheduler import ConstantLR, LinearLR, SequentialLR


def get_wsd_scheduler(optimizer, training_steps: int, warmup_steps: int = 300):
    """Build a warmup-stable learning rate schedule."""
    if warmup_steps <= 0:
        return ConstantLR(optimizer, factor=1.0, total_iters=max(1, training_steps))
    stable_steps = max(1, training_steps - warmup_steps)
    warmup_scheduler = LinearLR(optimizer, start_factor=1 / warmup_steps, total_iters=warmup_steps)
    stable_scheduler = ConstantLR(optimizer, factor=1.0, total_iters=stable_steps)
    return SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, stable_scheduler],
        milestones=[warmup_steps],
    )


def setup(rank: int, world_size: int, port) -> None:
    """Initialize a local single-node NCCL distributed process group."""
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def count_parameters(model, config: dict) -> None:
    """Log parameter counts and record them into `config`."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    embedding_params = sum(
        p.numel() for name, p in model.named_parameters() if ("lm_head" in name or "emb" in name)
    )
    non_embedding_params = total_params - embedding_params

    config["Total_parameters"] = total_params
    config["Trainable_parameters"] = trainable_params
    config["Embedding_parameters"] = embedding_params
    config["non-Embedding_parameters"] = non_embedding_params

    denom = max(total_params, 1)
    logging.info(f"Total parameters: {total_params:,}")
    logging.info(f"Trainable parameters: {trainable_params:,} ({trainable_params / denom * 100:.2f}%)")
    logging.info(f"Embedding parameters: {embedding_params:,} ({embedding_params / denom * 100:.2f}%)")
    logging.info(f"Non-embedding parameters: {non_embedding_params:,}")


def training_step(ddp_model, inputs: dict, rank: int, accumulation_steps: int) -> dict:
    """Run one microbatch forward and scaled backward pass."""
    inputs = {key: (value.to(rank) if value is not None else None) for key, value in inputs.items()}
    output = ddp_model(inputs=inputs)
    loss = output["loss"] / accumulation_steps
    loss.backward()
    return output["loss_info"]
