"""Parameter freezing and atomic adapter checkpoint I/O for MANTA."""
import os

import torch


def freeze_encoder(model) -> None:
    """Freeze encoder base weights while keeping role/special tokens and Elastic Allocator trainable."""
    for name, param in model.named_parameters():
        if name in ("role_tokens", "special_tokens") or name.startswith("allocator."):
            continue
        param.requires_grad = False


def freeze_decoder(model) -> None:
    """Freeze all parameters of the decoder backbone."""
    for _, param in model.named_parameters():
        param.requires_grad = False


def load_adapter(model, save_path_and_name: str = "adapter.pt", log: bool = False):
    """Load trainable MANTA adapter weights (LoRA, role/special tokens, Elastic Allocator)."""
    device = next(model.parameters()).device
    try:
        adapter_state_dict = torch.load(save_path_and_name, map_location="cpu", weights_only=True)
    except TypeError:
        adapter_state_dict = torch.load(save_path_and_name, map_location="cpu")

    if not isinstance(adapter_state_dict, dict) or not adapter_state_dict:
        raise ValueError(f"Adapter checkpoint is empty or invalid: {save_path_and_name}")

    adapter_state_dict = {k: v.to(device) for k, v in adapter_state_dict.items()}
    if log:
        print(f"[load_adapter] loading {len(adapter_state_dict)} tensors from {save_path_and_name}")

    incompatible = model.load_state_dict(adapter_state_dict, strict=False)
    matched = len(adapter_state_dict) - len(incompatible.unexpected_keys)
    if matched == 0:
        raise RuntimeError(
            f"Adapter checkpoint {save_path_and_name} matched 0 keys in model "
            f"(unexpected sample: {incompatible.unexpected_keys[:5]})"
        )
    if incompatible.unexpected_keys:
        raise RuntimeError(
            f"Adapter checkpoint {save_path_and_name} has unexpected keys: "
            f"{incompatible.unexpected_keys[:5]}"
        )

    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    missing_trainable = sorted(trainable_names - set(adapter_state_dict.keys()))
    if missing_trainable and log:
        print(
            f"[load_adapter] note: {len(missing_trainable)} trainable keys not in checkpoint "
            f"(e.g. {missing_trainable[:5]})"
        )
    return model


def save_adapter(model, save_path_and_name: str = "adapter.pt", log: bool = False) -> None:
    """Atomically save only trainable adapter parameters to disk."""
    adapter_names = set()
    for name, param in model.named_parameters():
        if param.requires_grad:
            if log:
                print("[Save Adapter]", name)
            adapter_names.add(name)

    state_dict = model.state_dict()
    adapter_state_dict = {
        name: param for name, param in state_dict.items() if name in adapter_names
    }
    tmp_path = f"{save_path_and_name}.tmp.{os.getpid()}"
    torch.save(adapter_state_dict, tmp_path)
    os.replace(tmp_path, save_path_and_name)
