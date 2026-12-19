#!/usr/bin/env python3
"""Aggregate SQuAD-normalized token-F1/EM reports from per-rank evaluator outputs.

Reads per-rank JSON files produced by `scripts/eval_k_sweep.py` or
`scripts/eval_adaptive.py`. Scores are averaged per dataset and then
macro-averaged across the six IID and six OOD full-MRQA splits. Each input
sample must contain `f1`, `em`, and `dataset` fields.
"""
import argparse
import glob
import json
import os
import statistics as st
import sys
from collections import defaultdict

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from eval_utils import is_iid


def aggregate_sources(sources):
    """Aggregate one or more `LABEL=GLOB` specifications into a metrics report dict."""
    report = {}
    for src in sources:
        label, pat = src.split("=", 1)
        per_key = defaultdict(lambda: defaultdict(list))
        per_key_em = defaultdict(lambda: defaultdict(list))
        seen_ids = defaultdict(set)
        files = sorted(glob.glob(pat))
        if not files:
            print(f"[warn] no files for {pat}")
            continue
        for fpath in files:
            with open(fpath, encoding="utf-8") as f:
                data = json.load(f)
            for key, samples in data.items():
                if not isinstance(samples, list):
                    continue
                for s in samples:
                    if "f1" not in s or "em" not in s:
                        raise KeyError(
                            f"{fpath}: sample id={s.get('id', '?')} has no 'f1'/'em' "
                            "field. Check the evaluator output."
                        )
                    if s["f1"] is None or s["em"] is None:
                        raise ValueError(
                            f"{fpath}: sample id={s.get('id', '?')} has null 'f1'/'em' "
                            "(was the evaluator run with --fidelity_only?)."
                        )
                    sid = s.get("id")
                    if sid is not None:
                        if sid in seen_ids[key]:
                            raise ValueError(
                                f"{fpath}: duplicate sample id={sid!r} for key={key!r} "
                                "(stale rank file from a previous GPU count?)."
                            )
                        seen_ids[key].add(sid)
                    per_key[key][s["dataset"]].append(s["f1"])
                    per_key_em[key][s["dataset"]].append(s["em"])

        for key, ds_map in per_key.items():
            all_f1 = [x for v in ds_map.values() for x in v]
            if not all_f1:
                continue
            iid_means = [st.mean(v) for d, v in ds_map.items() if is_iid(d)]
            ood_means = [st.mean(v) for d, v in ds_map.items() if not is_iid(d)]
            em_map = per_key_em[key]
            iid_em = [st.mean(v) for d, v in em_map.items() if is_iid(d)]
            ood_em = [st.mean(v) for d, v in em_map.items() if not is_iid(d)]
            report[f"{label} [{key}]"] = {
                "tok_iid_f1": round(100 * st.mean(iid_means), 2) if iid_means else None,
                "tok_ood_f1": round(100 * st.mean(ood_means), 2) if ood_means else None,
                "tok_iid_em": round(100 * st.mean(iid_em), 2) if iid_em else None,
                "tok_ood_em": round(100 * st.mean(ood_em), 2) if ood_em else None,
                "tok_overall_f1": round(100 * st.mean(all_f1), 2),
                "n": len(all_f1),
                "n_datasets_iid": len(iid_means),
                "n_datasets_ood": len(ood_means),
            }
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", action="append", required=True, help="LABEL=GLOB (repeatable)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    report = aggregate_sources(args.sources)
    txt = json.dumps(report, indent=1, ensure_ascii=False)
    print(txt)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(txt)
        print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
