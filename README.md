# Transformer from scratch

I built an encoder-decoder Transformer from scratch in PyTorch, using only basic tensor operations, and ran an ablation over five design choices on a decryption task: recovering English sentences from the Brown Corpus from their encrypted bit streams.

What I wrote by hand:

- Scaled dot-product attention, multi-head attention and grouped-query attention (`src/models/attention.py`)
- Sinusoidal positional encoding and rotary position embeddings (`src/models/positional.py`)
- LayerNorm and RMSNorm (`src/models/norm.py`)
- The encoder, decoder and full model (`src/models/transformer.py`)
- A BPE tokenizer (`src/dataset.py`)
- A Byte Latent Transformer with a local encoder, a global stack, a local decoder and patch cross-attention (`src/models/blt.py`), with patch boundaries set by the entropy of a bigram byte model (`src/entropy.py`)
- Training with a Noam schedule, greedy decoding, and the metrics: bit accuracy, sequence accuracy, Levenshtein distance, BLEU and ROUGE-L (`src/train.py`, `src/utils.py`)

Each configuration changes one thing from the base model:

| Config | Change | Positional encoding | Attention | Normalization | Input units |
|---|---|---|---|---|---|
| C1 | none (base) | sinusoidal | multi-head | LayerNorm | BPE, 1k vocabulary |
| C2 | positional encoding | RoPE | multi-head | LayerNorm | BPE, 1k vocabulary |
| C3 | attention | sinusoidal | grouped-query, 4 KV heads | LayerNorm | BPE, 1k vocabulary |
| C4 | normalization | sinusoidal | multi-head | RMSNorm | BPE, 1k vocabulary |
| C5 | tokenization | sinusoidal | multi-head | LayerNorm | bytes with BLT patches |

The full write-up is [Report.pdf](Report.pdf). Built for the Advanced NLP course at IIIT Hyderabad (Monsoon 2026).

## Papers

- Vaswani et al. [Attention Is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS 2017.
- Su et al. [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864). 2021.
- Ainslie et al. [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245). EMNLP 2023.
- Zhang and Sennrich. [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467). NeurIPS 2019.
- Pagnoni et al. [Byte Latent Transformer: Patches Scale Better Than Tokens](https://arxiv.org/abs/2412.09871). 2024.

## Setup

Python 3.10 or newer and a CUDA GPU (8 GB is enough).

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The data is in `data/` (`brown_cipher.txt` and `brown_plain.txt`, 5,000 aligned pairs). Training runs from `src/`:

```bash
cd src
python train.py --config C1 --epochs 80 --output_dir ../outputs --checkpoint_dir ../checkpoints
python train.py --config all --epochs 80 --output_dir ../outputs --checkpoint_dir ../checkpoints   # C1 to C5
```

Flags: `--config` (`C1` to `C5`, or `all`), `--epochs` (default 80), `--batch_size` (default 32), `--lr` (peak learning rate of the Noam schedule, default 1e-3), `--chunk_size` (segment length in bytes, default 192), `--output_dir` (plots and `final_comparison.json`), `--checkpoint_dir` (model files).

Plots, training logs and `final_comparison.json` from the final runs are in `outputs/`. Checkpoints for all five configurations are on [Hugging Face](https://huggingface.co/Sami-on-hugging-face/transformer-from-scratch), and the training runs are on [WandB](https://wandb.ai/m-sami-pune-vellore-institute-of-technology/anlp-assignment1).

## Results

Held-out test set, greedy decoding:

| Config | Loss | Token/byte acc | Bit acc | Exact sentences | BLEU | ROUGE-L | Levenshtein | Peak VRAM | Time per epoch |
|---|---|---|---|---|---|---|---|---|---|
| C1 (base) | 0.177 | 96.3% | 88.1% | 22% | 85.6 | 0.943 | 3.64 | 4,623 MB | 14.3 s |
| C2 (RoPE) | 0.058 | 99.5% | 98.5% | 86% | 98.8 | 0.995 | 0.24 | 4,625 MB | 13.5 s |
| C3 (GQA) | 0.184 | 96.1% | 89.3% | 22% | 85.5 | 0.937 | 3.71 | 4,615 MB | 13.3 s |
| C4 (RMSNorm) | 0.287 | 93.1% | 81.1% | 5% | 74.8 | 0.887 | 9.95 | 4,365 MB | 14.0 s |
| C5 (BLT) | 0.120 | 98.4% | 99.4% | 8% | 79.9 | 0.917 | 3.10 | 2,567 MB | 14.5 s |

- RoPE is the clear winner: 86% of test sentences come out exactly right, against 22% for the base model.
- BLT has the highest bit accuracy (99.4%) and uses 44% less GPU memory, but gets few sentences exactly right (8%).
- Grouped-query attention matches the base model with half the key/value projection parameters, and is the fastest per epoch.
- RMSNorm does worst. The report argues that LayerNorm's mean-centering helps on these balanced 0/1 inputs.
