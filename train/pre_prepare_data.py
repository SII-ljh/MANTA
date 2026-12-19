"""Prepare tokenized Stage 1 pretraining splits from raw text datasets."""
import argparse
import json
import os

import torch
from datasets import DatasetDict, load_dataset, load_from_disk
from tqdm import tqdm
from transformers import AutoTokenizer

_DEFAULT_OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
_VAL_RESERVE = 1000


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--work_dir",
        type=str,
        required=True,
        help="Directory containing config.json",
    )
    return parser.parse_args()


def _iter_raw_texts(dataset_repo: str):
    """Yield raw text strings from a local datasets dir or streaming HF repo."""
    if os.path.isdir(dataset_repo):
        dataset = load_from_disk(dataset_repo)
        if isinstance(dataset, DatasetDict):
            dataset = dataset["train"]
    else:
        dataset = load_dataset(dataset_repo, split="train", streaming=True)
    for example in dataset:
        text = example.get("text")
        if text:
            yield text


def tokenize_long_texts(texts, tokenizer, samples_num: int, min_len: int, max_len: int):
    """Tokenize and chunk raw texts into `(inputs, lm_target)` pretraining examples.

    Long documents (such as full PG-19 books) are split into non-overlapping
    `max_len`-token segments so every segment falls within `[min_len, max_len]`.
    """
    # Backbone-agnostic BOS: fall back to EOS when bos_token_id is unset (e.g., Qwen2.5).
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    target_total = samples_num + _VAL_RESERVE
    examples = []

    pbar = tqdm(total=target_total, desc="Tokenizing pretrain examples")
    for text in texts:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) < min_len:
            continue
        # Split long documents into non-overlapping max_len-token segments.
        for start in range(0, len(ids), max_len):
            seg = ids[start : start + max_len]
            if len(seg) < min_len:
                continue
            mid = len(seg) // 2
            examples.append(
                {
                    "inputs": torch.LongTensor([bos_id] + seg[:mid]),
                    "lm_target": torch.LongTensor(seg[mid:] + [eos_id]),
                }
            )
            pbar.update(1)
            if len(examples) >= target_total:
                pbar.close()
                return examples
    pbar.close()
    return examples


def get_examples(
    model_id,
    dataset_repo,
    samples_num,
    min_len,
    max_len,
    instruction_dataset_repo=None,
    output_dir=_DEFAULT_OUTPUT_DIR,
    load_eval: bool = True,
):
    """Load cached tokenized pretraining tensors or build them from `dataset_repo`."""
    os.makedirs(output_dir, exist_ok=True)
    model_name = model_id.rstrip("/").split("/")[-1]
    train_data_name = os.path.join(
        output_dir, f"train_{model_name}_{samples_num}samples_{min_len}-{max_len}len.pt"
    )
    eval_data_name = os.path.join(
        output_dir, f"eval_{model_name}_{samples_num}samples_{min_len}-{max_len}len.pt"
    )

    if os.path.exists(train_data_name) and (not load_eval or os.path.exists(eval_data_name)):
        print("loading data...")
        train_data = torch.load(train_data_name)
        eval_data = torch.load(eval_data_name) if load_eval else None
        return train_data, eval_data

    print(f"preparing data: {train_data_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    examples = tokenize_long_texts(
        _iter_raw_texts(dataset_repo), tokenizer, samples_num, min_len, max_len
    )

    val_size = min(_VAL_RESERVE, max(0, len(examples) - 1))
    eval_data = examples[:val_size]
    train_data = examples[val_size:]
    if not train_data:
        raise RuntimeError(
            f"Prepared 0 training examples from {dataset_repo!r} "
            f"(min_len={min_len}, max_len={max_len})."
        )

    torch.save(train_data, train_data_name)
    torch.save(eval_data, eval_data_name)
    return train_data, (eval_data if load_eval else None)


if __name__ == "__main__":
    args = parse_args()
    with open(os.path.join(args.work_dir, "config.json"), "r", encoding="utf-8") as f:
        config = json.load(f)

    training_config = config["pretrain_training_config"]
    config["data_config"]["model_id"] = training_config["model_id"]
    config["data_config"].setdefault("output_dir", _DEFAULT_OUTPUT_DIR)
    os.makedirs(config["data_config"]["output_dir"], exist_ok=True)

    get_examples(**config["data_config"])
