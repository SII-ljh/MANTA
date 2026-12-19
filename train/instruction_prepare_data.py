"""Prepare tokenized Stage 2 MRQA instruction-tuning splits."""
import argparse
import glob
import json
import os
import random
import re

import torch
from datasets import DatasetDict, load_dataset, load_from_disk
from tqdm import tqdm
from transformers import AutoTokenizer

_DEFAULT_OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
_SAMPLES_RE = re.compile(r"_(\d+)samples_instruction\.pt$")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--work_dir",
        type=str,
        required=True,
        help="Directory containing config.json",
    )
    return parser.parse_args()


def _sample_count_key(path: str) -> int:
    m = _SAMPLES_RE.search(os.path.basename(path))
    return int(m.group(1)) if m else -1


def get_examples_list(instruction_dataset_repo, split, output_dir=_DEFAULT_OUTPUT_DIR):
    """Load and cache raw QA examples for `split` from a HF repo or local dir."""
    os.makedirs(output_dir, exist_ok=True)
    repo_name = instruction_dataset_repo.rstrip("/").split("/")[-1]
    cache_path = os.path.join(output_dir, f"{repo_name}_{split}_instruction_dataset.json")
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    examples_list = []
    if os.path.isdir(instruction_dataset_repo):
        local_ds = load_from_disk(instruction_dataset_repo)
        if isinstance(local_ds, DatasetDict):
            splits = ["train"] if split == "train" else [s for s in ("test", "validation") if s in local_ds]
            for s in splits:
                for example in tqdm(local_ds[s], desc=f"Processing {s} examples"):
                    examples_list.append(example)
        else:
            for example in tqdm(local_ds, desc="Processing examples"):
                examples_list.append(example)
    elif split == "train":
        dataset = load_dataset(instruction_dataset_repo, split="train", streaming=True)
        for example in tqdm(dataset, desc="Processing examples"):
            examples_list.append(example)
    else:
        for eval_split in ("test", "validation"):
            dataset = load_dataset(instruction_dataset_repo, split=eval_split, streaming=True)
            for example in tqdm(dataset, desc=f"Processing {eval_split} examples"):
                examples_list.append(example)

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(examples_list, f, ensure_ascii=False)

    return examples_list


def get_ids(examples_list, tokenizer, split, max_context_tokens=0):
    """Tokenize QA examples into context, prompt/answer targets, and answer loss masks."""
    # Backbone-agnostic BOS: fall back to EOS when bos_token_id is unset (e.g., Qwen2.5).
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    ctx_prefix = [bos_id] + tokenizer("### Context:\n", add_special_tokens=False)["input_ids"]
    q_prefix = tokenizer("\n### Question:\n", add_special_tokens=False)["input_ids"]
    a_prefix = tokenizer("\n### Answer:\n", add_special_tokens=False)["input_ids"]

    examples = []
    min_len = None
    max_len = 0
    for example in tqdm(examples_list, desc="Tokenizing examples"):
        context = tokenizer(example["context"], add_special_tokens=False)["input_ids"]
        prompt = tokenizer(example["question"], add_special_tokens=False)["input_ids"]
        answer = tokenizer(example["answers"][0], add_special_tokens=False)["input_ids"]

        context_ids = ctx_prefix + context
        if max_context_tokens > 0 and len(context_ids) > max_context_tokens:
            context_ids = context_ids[:max_context_tokens]

        question_ids = q_prefix + prompt + a_prefix
        answer_ids = answer + [tokenizer.eos_token_id]

        tot_len = len(context_ids) + len(question_ids) + len(answer_ids)
        min_len = tot_len if min_len is None else min(min_len, tot_len)
        max_len = max(max_len, tot_len)

        inputs = torch.LongTensor(context_ids)
        if split == "test":
            examples.append({"input_ids": inputs, "lm_targets": torch.LongTensor(question_ids)})
        else:
            # Mask question prompt positions with -100 so loss is computed on answer tokens only.
            instruction_target = ([-100] * len(question_ids) + answer_ids)[1:]
            examples.append(
                {
                    "input_ids": inputs,
                    "lm_targets": torch.LongTensor(question_ids + answer_ids),
                    "instruction_target": torch.LongTensor(instruction_target),
                }
            )
    print(f"len range: [{min_len or 0}:{max_len}]")
    return examples


def get_examples(
    model_id,
    instruction_dataset_repo,
    samples_num,
    min_len=0,
    max_len=0,
    dataset_repo=None,
    max_context_tokens=0,
    output_dir=_DEFAULT_OUTPUT_DIR,
    load_eval: bool = True,
):
    """Load cached tokenized QA tensors or prepare them from `instruction_dataset_repo`."""
    os.makedirs(output_dir, exist_ok=True)
    model_name = model_id.rstrip("/").split("/")[-1]
    repo_name = instruction_dataset_repo.rstrip("/").split("/")[-1]
    train_data_name = os.path.join(
        output_dir, f"{repo_name}_train_{model_name}_{samples_num}samples_instruction.pt"
    )
    eval_data_name = os.path.join(
        output_dir, f"{repo_name}_eval_{model_name}_{samples_num}samples_instruction.pt"
    )

    if os.path.exists(train_data_name) and (not load_eval or os.path.exists(eval_data_name)):
        print("loading data...")
        train_data = torch.load(train_data_name)
        eval_data = torch.load(eval_data_name) if load_eval else None
        return train_data, eval_data

    # Reuse a cached dataset only if it has at least `samples_num` examples.
    train_glob = [
        p
        for p in glob.glob(
            os.path.join(output_dir, f"{repo_name}_train_{model_name}_*samples_instruction.pt")
        )
        if _sample_count_key(p) >= samples_num
    ]
    eval_glob = glob.glob(
        os.path.join(output_dir, f"{repo_name}_eval_{model_name}_*samples_instruction.pt")
    )
    if train_glob and (not load_eval or eval_glob):
        cand = min(train_glob, key=_sample_count_key)
        print(f"loading data (glob match): {cand}")
        train_data = torch.load(cand)[:samples_num]
        eval_data = torch.load(max(eval_glob, key=_sample_count_key)) if load_eval else None
        return train_data, eval_data

    print(f"preparing data: {train_data_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    train_examples_list = get_examples_list(
        instruction_dataset_repo, split="train", output_dir=output_dir
    )
    test_examples_list = get_examples_list(
        instruction_dataset_repo, split="test", output_dir=output_dir
    )

    # Use a local RNG so preparing data never overwrites the process-wide DDP seed.
    rng = random.Random(0)
    train_examples_list = list(train_examples_list)
    rng.shuffle(train_examples_list)
    train_examples_list = train_examples_list[:samples_num]

    train_data = get_ids(
        train_examples_list, tokenizer, split="train", max_context_tokens=max_context_tokens
    )
    test_data = get_ids(
        test_examples_list, tokenizer, split="test", max_context_tokens=max_context_tokens
    )

    torch.save(train_data, train_data_name)
    torch.save(test_data, eval_data_name)

    # Also save reference-answer metadata required by scripts/eval.sh.
    eval_meta_name = os.path.join(output_dir, f"{repo_name}_eval_{model_name}_meta.json")
    eval_meta = [
        {
            "id": i,
            "dataset": ex.get("subset", ex.get("dataset", "unknown")),
            "answers": ex["answers"],
        }
        for i, ex in enumerate(test_examples_list)
    ]
    with open(eval_meta_name, "w", encoding="utf-8") as f:
        json.dump(eval_meta, f, ensure_ascii=False)

    return train_data, (test_data if load_eval else None)


if __name__ == "__main__":
    args = parse_args()
    with open(os.path.join(args.work_dir, "config.json"), "r", encoding="utf-8") as f:
        config = json.load(f)

    training_config = config["sft_training_config"]
    config["data_config"]["model_id"] = training_config["model_id"]
    config["data_config"].setdefault("output_dir", _DEFAULT_OUTPUT_DIR)
    os.makedirs(config["data_config"]["output_dir"], exist_ok=True)

    train_examples, eval_examples = get_examples(**config["data_config"])
    print(f"Prepared {len(train_examples)} train examples and {len(eval_examples)} eval examples.")
