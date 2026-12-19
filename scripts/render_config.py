#!/usr/bin/env python3
"""Render a config template from ``configs/`` into a training work_dir.

The trainer (``train/matryoshka_trainer.py``) reads ``<work_dir>/config.json``.
This script takes one of the templates in ``configs/``, applies machine- and
run-specific settings (GPU count, step count, init checkpoint, backbone), and
writes the result.

Example
-------
    python scripts/render_config.py \
        --template configs/manta_1b_stage1.json \
        --work_dir experiment/manta_1b_stage1 \
        --model_id meta-llama/Llama-3.2-1B \
        --device_count 8 --total_steps 20000 --init SCRATCH

Arbitrary fields can be overridden with dotted keys, e.g.::

    --set matryoshka_training_config.use_allocator=false
    --set matryoshka_training_config.eps_grid='[0.01, 0.05, 0.1, 0.2, 0.3]'
"""
import argparse
import json
import os


def set_dotted(cfg: dict, dotted: str, raw: str) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            raise SystemExit(f"[render_config] no such config section: {k}")
        node = node[k]
    if keys[-1] not in node:
        print(f"[render_config] note: adding new key {dotted}")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw  # plain string, e.g. a path
    node[keys[-1]] = value


def render_config(args) -> str:
    with open(args.template, encoding="utf-8") as f:
        cfg = json.load(f)

    train_sections = [
        s for s in ("pretrain_training_config", "sft_training_config") if s in cfg
    ]
    if not train_sections:
        raise SystemExit("[render_config] template missing pretrain/sft training config section")

    if args.model_id:
        for s in train_sections:
            cfg[s]["model_id"] = args.model_id
        cfg["data_config"]["model_id"] = args.model_id

    for flag, section, key in (
        (args.total_steps, "matryoshka_training_config", "total_steps"),
        (args.init, "matryoshka_training_config", "init_adapter_path"),
        (args.ckpt_step_offset, "matryoshka_training_config", "ckpt_step_offset"),
    ):
        if flag is not None:
            cfg[section][key] = flag

    for flag, key in (
        (args.save_step, "save_step"),
        (args.lr, "learning_rate"),
        (args.lr_warmup_steps, "lr_warmup_steps"),
    ):
        if flag is not None:
            for s in train_sections:
                cfg[s][key] = flag

    overridden = set()
    for item in args.set:
        if "=" not in item:
            raise SystemExit(f"[render_config] --set expects DOTTED=VALUE, got {item!r}")
        dotted, raw = item.split("=", 1)
        set_dotted(cfg, dotted, raw)
        overridden.add(dotted)

    # Derive gradient accumulation last so --set overrides on batch-size fields stay consistent.
    if args.device_count is not None:
        if args.device_count < 1:
            raise SystemExit("[render_config] --device_count must be >= 1")
        for s in train_sections:
            per_dev = cfg[s].get("batch_size_per_device", 1)
            cfg[s]["device_count"] = args.device_count
            if f"{s}.gradient_accumulation_steps" in overridden:
                accum = cfg[s]["gradient_accumulation_steps"]
                derived_total = args.device_count * per_dev * accum
                if f"{s}.total_batch_size" in overridden:
                    if cfg[s]["total_batch_size"] != derived_total:
                        raise SystemExit(
                            f"[render_config] {s}.total_batch_size={cfg[s]['total_batch_size']} "
                            f"conflicts with device_count({args.device_count}) x "
                            f"batch_size_per_device({per_dev}) x grad_accum({accum})"
                        )
                else:
                    cfg[s]["total_batch_size"] = derived_total
                print(
                    f"[render_config] note: {s}.gradient_accumulation_steps set explicitly "
                    f"(total_batch_size={cfg[s]['total_batch_size']})"
                )
                continue
            total = cfg[s]["total_batch_size"]
            if total % (args.device_count * per_dev) != 0:
                raise SystemExit(
                    f"[render_config] total_batch_size {total} is not divisible by "
                    f"device_count {args.device_count} x batch_size_per_device {per_dev}"
                )
            cfg[s]["gradient_accumulation_steps"] = total // (args.device_count * per_dev)

    os.makedirs(os.path.join(args.work_dir, "output"), exist_ok=True)
    out = os.path.join(args.work_dir, "config.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    m = cfg["matryoshka_training_config"]
    sec = "pretrain_training_config" if m["data_mode"] == "pretrain" else "sft_training_config"
    print(f"[render_config] wrote {out}")
    print(
        f"[render_config]   stage={m['stage']} data_mode={m['data_mode']} "
        f"steps={m['total_steps']} lr={cfg[sec]['learning_rate']} "
        f"devices={cfg[sec]['device_count']} accum={cfg[sec]['gradient_accumulation_steps']} "
        f"init={m['init_adapter_path']}"
    )
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--template", required=True, help="a JSON file from configs/")
    p.add_argument(
        "--work_dir",
        required=True,
        help="experiment directory; config.json is written here",
    )
    p.add_argument("--model_id", default=None, help="HF id or local path of the backbone")
    p.add_argument(
        "--device_count",
        type=int,
        default=None,
        help="number of GPUs; gradient accumulation is derived from it",
    )
    p.add_argument("--total_steps", type=int, default=None)
    p.add_argument(
        "--init",
        default=None,
        help="init_adapter_path: 'SCRATCH' or a checkpoint .pt",
    )
    p.add_argument("--save_step", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--lr_warmup_steps", type=int, default=None)
    p.add_argument(
        "--ckpt_step_offset",
        type=int,
        default=None,
        help="steps already completed, for resumed runs",
    )
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="DOTTED=VALUE",
        help="override any config field (repeatable)",
    )
    return p.parse_args(argv)


def main():
    render_config(parse_args())


if __name__ == "__main__":
    main()
