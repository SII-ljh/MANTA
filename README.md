<div align="center">

<h1>MANTA</h1>

<p>
  <strong>Information-Adaptive Context Compression via Matryoshka Tokens and Tolerance-Conditioned Allocation</strong>
</p>

<p>
  <a href="https://iclr.cc/"><img src="https://img.shields.io/badge/ICLR_2027-Accepted-1F5C99?style=flat-square" alt="ICLR 2027 Accepted"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.2+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2E7D32?style=flat-square" alt="License: Apache-2.0"></a>
</p>

<p>
  <a href="https://github.com/SII-ljh">Jianhan Liao</a><sup>1,2*</sup> &nbsp;&middot;&nbsp;
  <a href="https://github.com/AuroraZengfh">Fanhu Zeng</a><sup>3*</sup> &nbsp;&middot;&nbsp;
  Yu Bao<sup>1,4</sup> &nbsp;&middot;&nbsp;
  Yikang Li<sup>1&dagger;</sup>
</p>

<p>
  <sub>
    <sup>1</sup>Shanghai Innovation Institute &nbsp;&middot;&nbsp;
    <sup>2</sup>Fudan University &nbsp;&middot;&nbsp;
    <sup>3</sup>Imperial College London &nbsp;&middot;&nbsp;
    <sup>4</sup>Harbin Institute of Technology
    <br>
    <sup>*</sup>Equal Contribution &nbsp;&middot;&nbsp; <sup>&dagger;</sup>Corresponding Author
  </sub>
</p>

<br>

<img src="assets/overview.png" width="98%" alt="MANTA Overview">

</div>

<br>

**MANTA** (**MA**tryoshka **N**esting with **T**olerance-conditioned **A**llocation) introduces *information-adaptive context compression*, turning the compression ratio into a continuous inference-time control within a single model:

- **Matryoshka Tokens** — Encode each context chunk into nested, importance-ordered Matryoshka tokens, where any prefix forms a valid, query-independent compressed representation.
- **Elastic Allocator** — Conditioned on a global tolerance, predicts each chunk's minimal sufficient allocation directly from its content—allocating more Matryoshka tokens to information-dense chunks and fewer to redundant ones without retraining.

---

## Results

<div align="center">
  <img src="assets/pareto.png" width="90%" alt="MANTA Pareto Frontier on MRQA">
</div>

<br>

Across compression ratios on MRQA, a single **MANTA** checkpoint consistently outperforms dedicated per-ratio baselines, improving average token-F1 by **+9.3% relative in-domain** and **+5.4% out-of-domain** over the strongest compression-matched baseline.

<div align="center">

| Method | Ratio | ID (F1 / EM) | OOD (F1 / EM) |
| :--- | :---: | :---: | :---: |
| Full-FT *(reference)* | 1× | 81.73 / 72.01 | 66.59 / 56.21 |
| ICAE | 64× | 45.70 / 34.85 | 34.26 / 25.78 |
| 500xC | 64× | 51.04 / 40.25 | 37.02 / 28.94 |
| SAC | 64× | 52.01 / 40.93 | 40.10 / 30.59 |
| **MANTA** | **65×** | **56.87 / 45.17** | **42.25 / 32.92** |
| **MANTA** | **134×** | **51.92 / 41.16** | **37.73 / 29.17** |

</div>

---

## Quick Start

```bash
# 1. Environment (install CUDA-matched PyTorch first)
conda create -n manta python=3.10 -y && conda activate manta
pip install -r requirements.txt
python tests/test_manta.py  # fast CPU self-check

# 2. Train (set DRYRUN=1 for a quick smoke check)
MODEL_ID=meta-llama/Llama-3.2-1B bash scripts/train.sh

# 3. Evaluate (Stage 2 prepares the MRQA eval split and metadata under train/output/)
EXP_DIR=experiment/manta_1b_stage2 \
EVAL_PT=train/output/mrqa_eval_Llama-3.2-1B_320000samples_instruction.pt \
EVAL_META=train/output/mrqa_eval_Llama-3.2-1B_meta.json \
TAG=manta_1b bash scripts/eval.sh
```

---

## Citation

```bibtex
@inproceedings{liao2027manta,
  title     = {MANTA: Information-Adaptive Context Compression via Matryoshka Tokens and Tolerance-Conditioned Allocation},
  author    = {Liao, Jianhan and Zeng, Fanhu and Bao, Yu and Li, Yikang},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

Released under the [Apache License 2.0](LICENSE).
