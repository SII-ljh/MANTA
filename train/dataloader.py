"""Iterable dataloader for Stage 1 pretraining and Stage 2 instruction tuning."""
import torch
from torch.utils.data import IterableDataset

LABEL_IGNORE = -100


def _pad_to_length(t: torch.Tensor, length: int, pad_value: int) -> torch.Tensor:
    """Right-pad (or trim) a 1-D LongTensor to `length` with `pad_value`."""
    cur = t.size(0)
    if cur == length:
        return t
    if cur > length:
        return t[:length]
    return torch.cat([t, t.new_full((length - cur,), pad_value)], dim=0)


class CompressDataset(IterableDataset):
    """Yield padded batches for pretraining (`inputs`/`lm_target`) or SFT examples."""

    def __init__(self, examples, batch_size: int, pad_token_id: int = 0):
        super().__init__()
        self.batch_size = batch_size
        self.pad_token_id = int(pad_token_id)
        self._is_pretrain = bool(examples) and ("inputs" in examples[0])
        if batch_size > 1 and examples:
            print("[WARN] batch_size_per_device > 1: sorting by length", flush=True)
            in_key = "inputs" if self._is_pretrain else "input_ids"
            self.examples = sorted(examples, key=lambda e: e[in_key].size(0), reverse=True)
        else:
            self.examples = examples

    def __iter__(self):
        if not self.examples:
            return
        bs = self.batch_size
        if self._is_pretrain:
            key_map = (("input_ids", "inputs"), ("lm_targets", "lm_target"))
        else:
            key_map = tuple((k, k) for k in self.examples[0].keys())

        bucket = {dst: [] for dst, _ in key_map}
        count = 0
        for example in self.examples:
            for dst, src in key_map:
                bucket[dst].append(example.get(src))
            count += 1
            if count == bs:
                yield self._make_batch(bucket)
                bucket = {dst: [] for dst, _ in key_map}
                count = 0
        # Drop any trailing partial batch.

    def _make_batch(self, bucket):
        out = {}
        for key, vals in bucket.items():
            if vals[0] is None:
                out[key] = None
                continue
            pad_val = LABEL_IGNORE if key == "instruction_target" else self.pad_token_id
            max_len = max(v.size(0) for v in vals)
            out[key] = torch.stack([_pad_to_length(v, max_len, pad_val) for v in vals])
        return out


def get_dataset(task_type: str, examples, batch_size: int, pad_token_id: int = 0):
    """Construct the dataset for `task_type`."""
    if task_type != "Compress":
        raise ValueError(f"Unsupported task_type: {task_type!r}")
    return CompressDataset(examples, batch_size, pad_token_id=pad_token_id)
