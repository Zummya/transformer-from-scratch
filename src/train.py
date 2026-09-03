import torch
import torch.nn as nn
import argparse
import os
import json
import time
import random
import numpy as np
from dataclasses import dataclass, field
from functools import partial

from utils import (
    compute_all_metrics,
    plot_training_curves,
    plot_ablation_comparison,
    plot_memory_speed_comparison,
    save_results
)


import wandb
from huggingface_hub import HfApi, upload_folder
try:
    from models.transformer import (
        EncoderDecoderTransformer,
        TransformerConfig,
        make_src_mask,
        make_tgt_mask
    )
    from models.blt import ByteLatentTransformer
except (ImportError, ValueError):
    from transformer import (
        EncoderDecoderTransformer,
        TransformerConfig,
        make_src_mask,
        make_tgt_mask
    )
    from blt import ByteLatentTransformer
from dataset import (
    get_dataloaders,
    BPETokenizer,
    CipherPlaintextByteDataset,
    bits_to_bytes,
    text_to_bytes
)


# train.py
#
# Main training loop for the cipher-to-plaintext seq2seq transformer.
# Trains and evaluates all five configurations (C1-C5) with WandB logging
# and HuggingFace Hub checkpoint upload.
#
# Usage:
#   python train.py --config C1
#   python train.py --config all
#   python train.py --config C1 --debug    (overfit one batch sanity check)


def set_seed(seed: int):
    """Set random seeds for full reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


@dataclass
class TrainingConfig:
    """
    All training hyperparameters in one place.
    Kept separate from TransformerConfig (which holds architecture choices)
    so that the same TrainingConfig is shared identically across C1-C5,
    ensuring a fair ablation comparison.
    """

    # Which configuration to train
    config_name: str = "C1"

    # Data paths
    cipher_path:   str = "../data/brown_cipher.txt"
    tokenizer_dir: str = "../tokenizers_v4"
    checkpoint_dir: str = "../checkpoints_v4"
    output_dir:    str = "../outputs_v4"

    # Training hyperparameters (identical across all configs per assignment)
    batch_size:    int   = 64
    num_epochs:    int   = 80
    early_stopping_patience: int = 12
    learning_rate: float = 1e-3    # peak LR for Noam schedule
    warmup_steps:  int   = 500
    label_smoothing: float = 0.1   # Vaswani et al. (2017) Section 5.4
    grad_clip:     float = 1.0
    weight_decay:  float = 1e-4
    seed:          int   = 42

    # Architecture hyperparameters (same across all configs)
    d_model:       int   = 256
    num_heads:     int   = 8
    num_layers:    int   = 4
    d_ff:          int   = 1024
    dropout:       float = 0.1
    max_seq_len:   int   = 256
    vocab_size:    int   = 1000    # BPE target vocab size

    # BLT specific (C5 only)
    patch_size:    int   = 4
    d_byte:        int   = 64
    num_local_layers: int = 2

    # Logging and upload
    wandb_project: str   = "anlp-assignment1"
    wandb_entity:  str   = ""       
    hf_repo_id:    str   = "Sami-on-hugging-face/transformer-from-scratch"      
    run_tag:       str   = "v4"      

    # Runtime
    device:        str   = field(default_factory=lambda: (
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    ))
    debug:         bool  = False    # overfit one batch if True


def parse_args() -> TrainingConfig:
    """
    Parse command line arguments and return a TrainingConfig.
    All fields of TrainingConfig are available as CLI arguments.
    """
    parser = argparse.ArgumentParser(
        description="Train cipher-to-plaintext transformer (C1-C5)"
    )

    parser.add_argument("--config",      type=str, default="C1",
                        choices=["C1", "C2", "C3", "C4", "C5", "all"],
                        help="which configuration to train")
    parser.add_argument("--epochs",      type=int,   default=80)
    parser.add_argument("--batch_size",  type=int,   default=64)
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--warmup",      type=int,   default=500)
    parser.add_argument("--label_smoothing", type=float, default=0.1,
                        help="label smoothing epsilon (Vaswani et al. 2017)")
    parser.add_argument("--early_stopping_patience", type=int, default=12,
                        help="stop training if validation loss does not improve for N epochs")
    parser.add_argument("--d_model",     type=int,   default=256)
    parser.add_argument("--num_heads",   type=int,   default=8)
    parser.add_argument("--num_layers",  type=int,   default=4)
    parser.add_argument("--d_ff",        type=int,   default=1024)
    parser.add_argument("--dropout",     type=float, default=0.1)
    parser.add_argument("--max_seq_len", type=int,   default=256)
    parser.add_argument("--vocab_size",  type=int,   default=1000)
    parser.add_argument("--patch_size",  type=int,   default=4)
    parser.add_argument("--seed",        type=int,   default=42)
    parser.add_argument("--cipher_path", type=str,   default="/home/trisanu2/ANLP_sami/assignment1/data/brown_cipher.txt")
    parser.add_argument("--plain_path",  type=str,   default="/home/trisanu2/ANLP_sami/assignment1/data/brown_plain.txt")
    parser.add_argument("--tokenizer_dir", type=str, default="../tokenizers_v4")
    parser.add_argument("--checkpoint_dir", type=str, default="../checkpoints_v4")
    parser.add_argument("--output_dir", type=str,    default="../outputs_v4")
    parser.add_argument("--wandb_project", type=str, default="anlp-assignment1")
    parser.add_argument("--wandb_entity",  type=str, default=None)
    parser.add_argument("--hf_repo_id",    type=str, default=None)
    parser.add_argument("--run_tag",       type=str, default="v4",
                        help="tag to append to run names (e.g., v4 -> C1_v4)")
    parser.add_argument("--debug", action="store_true",
                        help="overfit one batch to verify model capacity")

    args = parser.parse_args()

    cfg              = TrainingConfig()
    cfg.config_name  = args.config
    cfg.num_epochs   = args.epochs
    cfg.batch_size   = args.batch_size
    cfg.learning_rate = args.lr
    cfg.warmup_steps = args.warmup
    cfg.label_smoothing = args.label_smoothing
    cfg.early_stopping_patience = args.early_stopping_patience
    cfg.d_model      = args.d_model
    cfg.num_heads    = args.num_heads
    cfg.num_layers   = args.num_layers
    cfg.d_ff         = args.d_ff
    cfg.dropout      = args.dropout
    cfg.max_seq_len  = args.max_seq_len
    cfg.vocab_size   = args.vocab_size
    cfg.patch_size   = args.patch_size
    cfg.seed         = args.seed
    cfg.cipher_path  = args.cipher_path
    cfg.plain_path   = args.plain_path
    cfg.tokenizer_dir   = args.tokenizer_dir
    cfg.checkpoint_dir  = args.checkpoint_dir
    cfg.output_dir      = args.output_dir
    cfg.wandb_project   = args.wandb_project
    if args.wandb_entity is not None:
        cfg.wandb_entity = args.wandb_entity
    if args.hf_repo_id is not None:
        cfg.hf_repo_id = args.hf_repo_id
    cfg.run_tag         = args.run_tag
    cfg.debug           = args.debug

    return cfg

def get_noam_scheduler(
    optimizer: torch.optim.Optimizer,
    d_model: int,
    warmup_steps: int
) -> torch.optim.lr_scheduler.LambdaLR:
    """
    Noam learning rate schedule from 'Attention Is All You Need' Section 5.3.

    lr = d_model^(-0.5) * min(step^(-0.5), step * warmup_steps^(-1.5))

    Linearly increases LR from 0 to peak during warmup_steps, then
    decays as the inverse square root of the step number.

    The optimizer's initial lr is used as a scaling factor on top of
    the Noam formula (set optimizer lr=1.0 to use Noam exactly, or
    set it to a custom peak lr to scale the schedule).

    Args:
        optimizer:     the optimizer to wrap
        d_model:       model dimension, controls the peak LR magnitude
        warmup_steps:  number of warmup steps

    Returns:
        LambdaLR scheduler, call .step() after each optimizer step
    """
    def noam_lambda(current_step: int) -> float:
        # Avoid division by zero at step 0
        current_step = max(current_step, 1)
        # Normalized so the lambda peaks at exactly 1.0 when
        # current_step == warmup_steps. This makes the optimizer's base lr
        # (training_cfg.learning_rate) the ACTUAL peak learning rate,
        # instead of being additionally scaled down by d_model^-0.5 as in
        # the raw formula from "Attention Is All You Need" Section 5.3.
        # (d_model no longer appears in the formula — it cancels out
        # exactly when normalizing against the raw peak value.)
        return (warmup_steps ** 0.5) * min(
            current_step ** -0.5,
            current_step * warmup_steps ** -1.5
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=noam_lambda)

def compute_loss(
    logits: torch.Tensor,
    tgt_label: torch.Tensor,
    pad_idx: int,
    label_smoothing: float = 0.0
) -> torch.Tensor:
    """
    Compute cross-entropy loss between predicted logits and target labels,
    ignoring padding positions and optionally applying label smoothing.

    Args:
        logits:          (Batch, SeqLen, vocab_size) raw unnormalized scores
        tgt_label:       (Batch, SeqLen) target token IDs
        pad_idx:         token ID to ignore in the loss computation
        label_smoothing: epsilon for label smoothing (Vaswani et al. 2017)

    Returns:
        scalar loss tensor
    """
    vocab_size = logits.size(-1)

    # CrossEntropyLoss expects:
    #   input:  (N, C)  where N = batch*seq, C = num classes
    #   target: (N,)
    # Reshape from (B, S, V) -> (B*S, V) and (B, S) -> (B*S,)
    logits_flat = logits.reshape(-1, vocab_size)
    labels_flat = tgt_label.reshape(-1)

    # ignore_index tells CrossEntropyLoss to skip positions where the
    # label equals pad_idx, both in the loss value and in gradients.
    loss_fn = nn.CrossEntropyLoss(
        ignore_index=pad_idx,
        label_smoothing=label_smoothing
    )

    return loss_fn(logits_flat, labels_flat)

def compute_accuracy(
    logits: torch.Tensor,
    tgt_label: torch.Tensor,
    pad_idx: int
) -> float:
    """
    Compute token-level accuracy, ignoring padding positions.

    Args:
        logits:    (Batch, SeqLen, vocab_size) raw unnormalized scores
        tgt_label: (Batch, SeqLen) target token IDs
        pad_idx:   token ID to exclude from accuracy computation

    Returns:
        float, fraction of correctly predicted non-padding tokens
    """
    # Predicted token at each position is the argmax over vocab dimension.
    # (B, S, V) -> (B, S)
    predictions = logits.argmax(dim=-1)

    # Mask out padding positions.
    non_pad_mask = (tgt_label != pad_idx)

    # Count correct predictions only at non-padding positions.
    correct = (predictions == tgt_label) & non_pad_mask

    num_correct = correct.sum().item()
    num_total   = non_pad_mask.sum().item()

    # Avoid division by zero for degenerate all-padding batches.
    if num_total == 0:
        return 0.0

    return num_correct / num_total

@torch.no_grad()
def greedy_decode(
    model:      EncoderDecoderTransformer,
    src:        torch.Tensor,
    src_mask:   torch.Tensor,
    max_len:    int,
    bos_id:     int,
    eos_id:     int,
    pad_id:     int,
    device:     str
) -> torch.Tensor:
    """
    Autoregressive greedy decoding for the standard transformer (C1-C4).

    Encodes the source once, then generates target tokens one at a time,
    always picking the highest-probability next token, until EOS is
    produced or max_len is reached.

    Args:
        model:    trained EncoderDecoderTransformer, in eval() mode
        src:      (Batch, SeqLen_src) source token IDs
        src_mask: (Batch, 1, 1, SeqLen_src) padding mask
        max_len:  maximum number of tokens to generate
        bos_id:   beginning of sequence token ID
        eos_id:   end of sequence token ID
        pad_id:   padding token ID, used to pad finished sequences
        device:   torch device

    Returns:
        (Batch, generated_len) predicted token IDs, includes BOS at
        position 0 but not necessarily EOS if max_len was reached first.
    """
    model.eval()
    B = src.size(0)

    # Encode the source sequence once. Reused at every decoding step.
    enc_output = model.encode(src, src_mask=src_mask)

    # Start every sequence in the batch with just the BOS token.
    decoded = torch.full((B, 1), bos_id, dtype=torch.long, device=device)

    # Track which sequences in the batch have already produced EOS,
    # so we stop updating them (but keep decoding the rest of the batch).
    finished = torch.zeros(B, dtype=torch.bool, device=device)

    for _ in range(max_len - 1):
        # Build causal mask for the current (growing) decoder sequence.
        tgt_mask = make_tgt_mask(decoded, pad_idx=pad_id).to(device)

        # Decode with current partial sequence.
        dec_output = model.decode(decoded, enc_output, src_mask=src_mask, tgt_mask=tgt_mask)

        # Project only the LAST position's output to get next-token logits.
        # (B, S, d_model) -> take last position -> (B, d_model) -> (B, vocab_size)
        next_logits = model.output_projection(dec_output[:, -1, :])

        # Greedy choice: highest probability token.
        next_token = next_logits.argmax(dim=-1, keepdim=True)   # (B, 1)

        # For sequences already finished, force-pad instead of appending
        # a real prediction (keeps shape consistent without corrupting
        # finished outputs with further generation).
        next_token = torch.where(
            finished.unsqueeze(1),
            torch.full_like(next_token, pad_id),
            next_token
        )

        decoded = torch.cat([decoded, next_token], dim=1)

        # Update finished mask: a sequence is finished once it produces EOS.
        finished = finished | (next_token.squeeze(1) == eos_id)

        # Early exit if the entire batch is finished.
        if finished.all():
            break

    return decoded


@torch.no_grad()
def greedy_decode_blt(
    model,
    src_bytes: torch.Tensor,
    src_boundaries: torch.Tensor,
    src_num_patches: torch.Tensor,
    max_len: int,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    device: str,
    tgt_threshold: float = 3.7738
) -> torch.Tensor:
    """
    Autoregressive greedy decoding for the Byte Latent Transformer (C5) with dynamic boundaries.
    """
    model.eval()
    B = src_bytes.size(0)

    decoded  = torch.full((B, 1), bos_id, dtype=torch.long, device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)

    # Instantiate lightweight dynamic segmenter for target decoding
    from entropy import BigramEntropyEstimator, DynamicBoundarySegmenter
    tgt_estimator = BigramEntropyEstimator(vocab_size=260)
    for p in [
        "../checkpoints_v6/tgt_estimator_probs.npy",
        "checkpoints_v6/tgt_estimator_probs.npy",
        "../checkpoints_v5/tgt_estimator_probs.npy",
        "checkpoints_v5/tgt_estimator_probs.npy",
        "../checkpoints_v4/tgt_estimator_probs.npy",
        "checkpoints_v4/tgt_estimator_probs.npy",
        "../checkpoints_chunked/tgt_estimator_probs.npy",
        "checkpoints_chunked/tgt_estimator_probs.npy"
    ]:
        if os.path.exists(p):
            tgt_estimator.load(p)
            break
    tgt_segmenter = DynamicBoundarySegmenter(tgt_estimator, threshold=tgt_threshold)

    for _ in range(max_len - 1):
        # Compute dynamic boundaries for current target generation
        tgt_bounds_list = [tgt_segmenter.segment_sequence(decoded[b].tolist()) for b in range(B)]
        max_p = max(len(b) for b in tgt_bounds_list)
        tgt_bounds = torch.zeros((B, max_p), dtype=torch.long, device=device)
        for b, b_seq in enumerate(tgt_bounds_list):
            tgt_bounds[b, :len(b_seq)] = torch.tensor(b_seq, dtype=torch.long, device=device)
        tgt_num_p = torch.tensor([len(b) for b in tgt_bounds_list], dtype=torch.long, device=device)

        logits = model(src_bytes, decoded, src_boundaries, src_num_patches, tgt_bounds, tgt_num_p)

        last_pos = decoded.size(1) - 1
        next_logits = logits[:, last_pos, :]
        next_token = next_logits.argmax(dim=-1, keepdim=True)

        next_token = torch.where(
            finished.unsqueeze(1),
            torch.full_like(next_token, pad_id),
            next_token
        )

        decoded = torch.cat([decoded, next_token], dim=1)
        finished = finished | (next_token.squeeze(1) == eos_id)

        if finished.all():
            break

    return decoded

def decode_ids_to_text_subword(ids: list, tokenizer: "BPETokenizer") -> str:
    """
    Decode a list of BPE token IDs back into a plaintext string.
    Strips BOS/EOS/PAD automatically since BPETokenizer.decode skips
    any token not present in the string vocabulary (special tokens
    are stored as strings, not byte tuples, and are filtered out).

    Args:
        ids:       list of int token IDs (may include BOS, EOS, PAD)
        tokenizer: trained BPETokenizer for the plaintext side

    Returns:
        decoded UTF-8 string
    """
    return tokenizer.decode_to_text(ids)


def decode_ids_to_text_bytes(ids: list) -> str:
    """
    Decode a list of raw byte-level token IDs (C5, BLT) back into text.

    Reverses the BYTE_OFFSET shift applied in CipherPlaintextByteDataset
    and stops at the first EOS token. Special tokens (PAD, BOS, EOS)
    are filtered out before reconstructing bytes.

    Args:
        ids: list of int token IDs (BYTE_OFFSET shifted, may include
             BOS=1, EOS=2, PAD=0)

    Returns:
        decoded UTF-8 string, with decoding errors replaced
    """
    real_bytes = []
    for id_ in ids:
        if id_ in (
            CipherPlaintextByteDataset.PAD_ID,
            CipherPlaintextByteDataset.BOS_ID,
            CipherPlaintextByteDataset.EOS_ID,
            CipherPlaintextByteDataset.UNK_ID
        ):
            continue
        real_byte = id_ - CipherPlaintextByteDataset.BYTE_OFFSET
        if 0 <= real_byte <= 255:
            real_bytes.append(real_byte)

    return bytes(real_bytes).decode("utf-8", errors="replace")


def truncate_at_eos(ids: list, eos_id: int) -> list:
    """
    Truncate a generated token ID sequence at the first EOS occurrence.
    If EOS is never produced (max_len reached first), returns the
    sequence unchanged.

    Args:
        ids:    list of int token IDs
        eos_id: end of sequence token ID

    Returns:
        truncated list, EOS itself is excluded from the output
    """
    if eos_id in ids:
        return ids[:ids.index(eos_id)]
    return ids

@torch.no_grad()
def evaluate(
    model,
    dataloader,
    config_name: str,
    training_cfg: TrainingConfig,
    tgt_tokenizer=None,
    num_decode_samples: int = 50
) -> dict:
    """
    Full evaluation over a dataloader: loss, token accuracy, and
    text-level generation metrics (BLEU, ROUGE-L, Levenshtein) computed
    on a subset of examples via greedy decoding.

    Args:
        model:              trained model (EncoderDecoderTransformer or
                             ByteLatentTransformer), will be set to eval()
        dataloader:         val or test DataLoader
        config_name:        "C1" through "C5", determines decode path
        training_cfg:       TrainingConfig with device, pad_id, etc.
        tgt_tokenizer:      BPETokenizer for C1-C4, None for C5
        num_decode_samples: max number of examples to run greedy decode
                             on (generation is slow, so we sample a
                             subset rather than the full val/test set)

    Returns:
        dict with keys: loss, accuracy, bleu, rouge_l, levenshtein
    """
    model.eval()
    device = training_cfg.device

    total_loss     = 0.0
    total_accuracy = 0.0
    num_batches    = 0

    all_predictions = []
    all_references  = []
    decoded_count   = 0

    pad_id = 0    # PAD_ID is always 0 in both BPETokenizer and byte dataset
    bos_id = 1
    eos_id = 2

    for batch in dataloader:
        src       = batch["src"].to(device)
        tgt_input = batch["tgt_input"].to(device)
        tgt_label = batch["tgt_label"].to(device)

        if config_name != "C5":
            src_mask = make_src_mask(src, pad_idx=pad_id).to(device)
            tgt_mask = make_tgt_mask(tgt_input, pad_idx=pad_id).to(device)
            logits   = model(src, tgt_input, src_mask, tgt_mask)
        else:
            src_bounds = batch["src_boundaries"].to(device)
            src_num_p  = batch["src_num_patches"].to(device)
            tgt_bounds = batch["tgt_boundaries"].to(device)
            tgt_num_p  = batch["tgt_num_patches"].to(device)
            logits     = model(src, tgt_input, src_bounds, src_num_p, tgt_bounds, tgt_num_p)

        loss     = compute_loss(logits, tgt_label, pad_id)
        accuracy = compute_accuracy(logits, tgt_label, pad_id)

        total_loss     += loss.item()
        total_accuracy += accuracy
        num_batches    += 1

        if decoded_count < num_decode_samples:
            remaining  = num_decode_samples - decoded_count
            batch_size = src.size(0)
            take       = min(remaining, batch_size)

            src_subset = src[:take]

            if config_name != "C5":
                src_mask_subset = make_src_mask(src_subset, pad_idx=pad_id).to(device)
                generated = greedy_decode(
                    model, src_subset, src_mask_subset,
                    max_len=training_cfg.max_seq_len,
                    bos_id=bos_id, eos_id=eos_id, pad_id=pad_id,
                    device=device
                )
            else:
                src_bounds_sub = batch["src_boundaries"][:take].to(device)
                src_num_p_sub  = batch["src_num_patches"][:take].to(device)
                generated = greedy_decode_blt(
                    model, src_subset, src_bounds_sub, src_num_p_sub,
                    max_len=training_cfg.max_seq_len,
                    bos_id=bos_id, eos_id=eos_id, pad_id=pad_id,
                    device=device
                )

            for i in range(take):
                pred_ids = truncate_at_eos(generated[i].tolist(), eos_id)
                ref_ids  = truncate_at_eos(tgt_label[i].tolist(), eos_id)

                if config_name != "C5":
                    pred_text = decode_ids_to_text_subword(pred_ids, tgt_tokenizer)
                    ref_text  = decode_ids_to_text_subword(ref_ids, tgt_tokenizer)
                else:
                    pred_text = decode_ids_to_text_bytes(pred_ids)
                    ref_text  = decode_ids_to_text_bytes(ref_ids)

                all_predictions.append(pred_text)
                all_references.append(ref_text)

            decoded_count += take

    avg_loss     = total_loss / num_batches
    avg_accuracy = total_accuracy / num_batches

    text_metrics = compute_all_metrics(all_predictions, all_references, config_name)

    return {
        "loss":             avg_loss,
        "accuracy":         avg_accuracy,
        "bit_accuracy":     text_metrics["bit_accuracy"],
        "seq_accuracy":     text_metrics["sequence_accuracy"],
        "levenshtein":      text_metrics["levenshtein"],
        "bleu":             text_metrics["bleu"],
        "rouge_l":          text_metrics["rouge_l"],
        "sample_predictions": list(zip(all_predictions[:5], all_references[:5]))
    }


def save_checkpoint(
    model,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_loss: float,
    path: str,
    config_name: str
):
    """
    Save a full training checkpoint including model weights, optimizer
    state, and metadata needed to resume training or reload for inference.

    Args:
        model:       the model being trained
        optimizer:   optimizer, saved so training can be resumed exactly
        epoch:       current epoch number
        val_loss:    validation loss at this checkpoint, used for
                     tracking the best checkpoint
        path:        file path to save to
        config_name: "C1" through "C5", saved for reference
    """
    checkpoint = {
        "model_state_dict":     model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch":                epoch,
        "val_loss":             val_loss,
        "config_name":          config_name
    }
    torch.save(checkpoint, path)


def load_checkpoint(
    path: str,
    model,
    optimizer: torch.optim.Optimizer = None
) -> dict:
    """
    Load a checkpoint into an existing model (and optionally optimizer).

    Args:
        path:      file path to load from
        model:     model instance to load weights into, must match the
                   architecture used when the checkpoint was saved
        optimizer: optional optimizer to restore state into, for
                   resuming training. Pass None for inference-only loading.

    Returns:
        dict with keys epoch, val_loss, config_name (metadata from
        the checkpoint, useful for logging/verification)
    """
    checkpoint = torch.load(path, map_location="cpu")

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return {
        "epoch":       checkpoint.get("epoch", -1),
        "val_loss":    checkpoint.get("val_loss", None),
        "config_name": checkpoint.get("config_name", "unknown")
    }


def upload_checkpoint_to_hf(
    checkpoint_path: str,
    hf_repo_id: str,
    config_name: str
):
    hf_token = os.environ.get("HF_TOKEN", None)
    api = HfApi(token=hf_token)

    try:
        api.create_repo(repo_id=hf_repo_id, exist_ok=True, token=hf_token)
        filename_in_repo = f"{config_name}/{os.path.basename(checkpoint_path)}"

        api.upload_file(
            path_or_fileobj=checkpoint_path,
            path_in_repo=filename_in_repo,
            repo_id=hf_repo_id,
            repo_type="model",
            token=hf_token
        )
        print(f"Uploaded checkpoint to https://huggingface.co/{hf_repo_id}/blob/main/{filename_in_repo}")
    except Exception as e:
        print(f"Warning: HuggingFace upload failed: {e}")
        print("Checkpoint remains saved locally at:", checkpoint_path)


def train_one_config(training_cfg: TrainingConfig):
    """
    Full training pipeline for a single configuration (C1 through C5).

    Loads data, builds the model, trains for training_cfg.num_epochs,
    logs everything to WandB, saves the best checkpoint, and returns
    final test set metrics.

    Args:
        training_cfg: TrainingConfig with config_name set to the
                       configuration to train

    Returns:
        dict of final test metrics
    """
    set_seed(training_cfg.seed)
    device      = training_cfg.device
    config_name = training_cfg.config_name

    print("=" * 60)
    print(f"TRAINING CONFIGURATION: {config_name}")
    print("=" * 60)
    print(f"Device: {device}")

    # ================================================================
    # 1. Data
    # ================================================================
    train_loader, val_loader, test_loader, src_tokenizer, tgt_tokenizer = (
        get_dataloaders(
            config_name=config_name,
            cipher_path=training_cfg.cipher_path,
            plain_path=training_cfg.plain_path,
            batch_size=training_cfg.batch_size,
            max_seq_len=training_cfg.max_seq_len,
            vocab_size=training_cfg.vocab_size,
            tokenizer_dir=training_cfg.tokenizer_dir,
            seed=training_cfg.seed
        )
    )

    # ================================================================
    # 2. Model
    # ================================================================
    if config_name != "C5":
        src_vocab_size = src_tokenizer.vocab_size
        tgt_vocab_size = tgt_tokenizer.vocab_size

        config_fn = getattr(TransformerConfig, config_name)
        model_config = config_fn(
            d_model=training_cfg.d_model,
            num_heads=training_cfg.num_heads,
            num_layers=training_cfg.num_layers,
            d_ff=training_cfg.d_ff,
            dropout=training_cfg.dropout,
            max_seq_len=training_cfg.max_seq_len,
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size
        )
        model = EncoderDecoderTransformer(model_config).to(device)
    else:
        # C5: byte vocab size is fixed at 260 (256 bytes + 4 special tokens)
        # as established in CipherPlaintextByteDataset.
        model = ByteLatentTransformer(
            d_model=training_cfg.d_model,
            num_heads=training_cfg.num_heads,
            num_layers=training_cfg.num_layers,
            d_ff=training_cfg.d_ff,
            dropout=training_cfg.dropout,
            d_byte=training_cfg.d_byte,
            byte_vocab_size=260,
            max_seq_len_bytes=training_cfg.max_seq_len,
            num_local_layers=training_cfg.num_local_layers
        ).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")

    # Track per-epoch metrics for plotting
    history = {
        "train_loss":     [],
        "val_loss":       [],
        "train_accuracy": [],
        "val_accuracy":   [],
    }

    # Track epoch times for C1 vs C5 memory/speed comparison
    epoch_times = []

    # ================================================================
    # 3. Optimizer and scheduler
    # ================================================================
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training_cfg.learning_rate,
        betas=(0.9, 0.98),
        eps=1e-9,
        weight_decay=training_cfg.weight_decay
    )
    scheduler = get_noam_scheduler(
        optimizer,
        d_model=training_cfg.d_model,
        warmup_steps=training_cfg.warmup_steps
    )

    # ================================================================
    # 4. WandB init
    # ================================================================
    run_name = f"{config_name}_{training_cfg.run_tag}" if training_cfg.run_tag else f"{config_name}-run"
    run = wandb.init(
        project=training_cfg.wandb_project,
        entity=training_cfg.wandb_entity if training_cfg.wandb_entity else None,
        name=run_name,
        config={
            "config_name":    config_name,
            "d_model":        training_cfg.d_model,
            "num_heads":      training_cfg.num_heads,
            "num_layers":     training_cfg.num_layers,
            "d_ff":           training_cfg.d_ff,
            "dropout":        training_cfg.dropout,
            "batch_size":     training_cfg.batch_size,
            "learning_rate":  training_cfg.learning_rate,
            "warmup_steps":   training_cfg.warmup_steps,
            "num_epochs":     training_cfg.num_epochs,
            "vocab_size":     training_cfg.vocab_size,
            "num_parameters": num_params,
        }
    )
    wandb.watch(model, log="gradients", log_freq=100)
    if torch.cuda.is_available() and "cuda" in device:
        torch.cuda.reset_peak_memory_stats(device)

    # ================================================================
    # 5. Training loop
    # ================================================================
    pad_id      = 0
    global_step = 0
    best_val_loss = float("inf")
    patience_counter = 0
    patience = getattr(training_cfg, "early_stopping_patience", 12)

    os.makedirs(training_cfg.checkpoint_dir, exist_ok=True)
    chk_suffix = f"_{training_cfg.run_tag}" if training_cfg.run_tag else ""
    checkpoint_path = os.path.join(
        training_cfg.checkpoint_dir, f"{config_name}{chk_suffix}_best.pt"
    )

    for epoch in range(training_cfg.num_epochs):
        model.train()
        epoch_start = time.time()

        epoch_loss     = 0.0
        epoch_accuracy = 0.0
        num_batches    = 0

        for batch in train_loader:
            src       = batch["src"].to(device)
            tgt_input = batch["tgt_input"].to(device)
            tgt_label = batch["tgt_label"].to(device)

            optimizer.zero_grad()

            if config_name != "C5":
                src_mask = make_src_mask(src, pad_idx=pad_id).to(device)
                tgt_mask = make_tgt_mask(tgt_input, pad_idx=pad_id).to(device)
                logits   = model(src, tgt_input, src_mask, tgt_mask)
            else:
                src_bounds = batch["src_boundaries"].to(device)
                src_num_p  = batch["src_num_patches"].to(device)
                tgt_bounds = batch["tgt_boundaries"].to(device)
                tgt_num_p  = batch["tgt_num_patches"].to(device)
                logits     = model(src, tgt_input, src_bounds, src_num_p, tgt_bounds, tgt_num_p)

            loss = compute_loss(
                logits, tgt_label, pad_id,
                label_smoothing=training_cfg.label_smoothing
            )
            loss.backward()

            # Gradient clipping prevents exploding gradients, which is
            # especially important early in training when the Noam
            # schedule's warmup phase has not yet stabilized updates.
            torch.nn.utils.clip_grad_norm_(model.parameters(), training_cfg.grad_clip)

            optimizer.step()
            scheduler.step()

            accuracy = compute_accuracy(logits, tgt_label, pad_id)

            epoch_loss     += loss.item()
            epoch_accuracy += accuracy
            num_batches    += 1
            global_step    += 1

            # Step-level logging, useful for observing the Noam warmup
            # curve and short-term loss fluctuations.
            if global_step % 20 == 0:
                current_lr = scheduler.get_last_lr()[0]
                wandb.log({
                    "train/step_loss": loss.item(),
                    "train/step_accuracy": accuracy,
                    "train/learning_rate": current_lr,
                    "global_step": global_step
                })

        avg_train_loss     = epoch_loss / num_batches
        avg_train_accuracy = epoch_accuracy / num_batches
        epoch_time          = time.time() - epoch_start


        # ============================================================
        # Validation
        # ============================================================
        val_metrics = evaluate(
            model, val_loader, config_name, training_cfg,
            tgt_tokenizer=tgt_tokenizer,
            num_decode_samples=50
        )

        # Record history for plotting
        history["train_loss"].append(avg_train_loss)
        history["train_accuracy"].append(avg_train_accuracy)
        history["val_loss"].append(val_metrics["loss"])
        history["val_accuracy"].append(val_metrics["accuracy"])
        epoch_times.append(epoch_time)

        print(
            f"Epoch {epoch+1}/{training_cfg.num_epochs} "
            f"[{epoch_time:.1f}s] | "
            f"train_loss={avg_train_loss:.4f} "
            f"train_acc={avg_train_accuracy:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} "
            f"val_bit_acc={val_metrics['bit_accuracy']:.4f} "
            f"val_seq_acc={val_metrics['seq_accuracy']:.4f} "
            f"val_bleu={val_metrics['bleu'] or 0.0:.2f} "
            f"val_rougeL={val_metrics['rouge_l'] or 0.0:.4f} "
            f"val_lev={val_metrics['levenshtein']:.2f}"
        )

        peak_gpu_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            if torch.cuda.is_available() and "cuda" in device
            else 0.0
        )

        wandb.log({
            "epoch":                    epoch + 1,
            "train/epoch_loss":         avg_train_loss,
            "train/epoch_accuracy":     avg_train_accuracy,
            "val/loss":                 val_metrics["loss"],
            "val/accuracy":             val_metrics["accuracy"],
            "val/bit_accuracy":         val_metrics["bit_accuracy"],
            "val/seq_accuracy":         val_metrics["seq_accuracy"],
            "val/bleu":                 val_metrics["bleu"] or 0.0,
            "val/rouge_l":              val_metrics["rouge_l"] or 0.0,
            "val/levenshtein":          val_metrics["levenshtein"],
            "epoch_time_sec":           epoch_time,
            "peak_gpu_mem_mb":          peak_gpu_mb,
        })


        # Log a few sample predictions as a WandB table for qualitative
        # inspection, refreshed each epoch.
        if val_metrics["sample_predictions"]:
            table = wandb.Table(columns=["prediction", "reference"])
            for pred, ref in val_metrics["sample_predictions"]:
                table.add_data(pred, ref)
            wandb.log({"val/sample_predictions": table})

        # ============================================================
        # Checkpointing & Early Stopping
        # ============================================================
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            patience_counter = 0
            save_checkpoint(
                model, optimizer, epoch, val_metrics["loss"],
                checkpoint_path, config_name
            )
            print(f"  -> new best val_loss {best_val_loss:.4f}, checkpoint saved")
        else:
            patience_counter += 1
            print(f"  -> no improvement for {patience_counter}/{patience} epochs")
            if patience_counter >= patience:
                print(f"\nEarly stopping triggered at epoch {epoch}! Reverting to best checkpoint (val_loss={best_val_loss:.4f}).")
                break


    # ================================================================
    # 6. Final test evaluation using best checkpoint
    # ================================================================
    print("\nLoading best checkpoint for final test evaluation...")
    load_checkpoint(checkpoint_path, model)

    test_metrics = evaluate(
        model, test_loader, config_name, training_cfg,
        tgt_tokenizer=tgt_tokenizer,
        num_decode_samples=100
    )

    print("\n" + "=" * 60)
    print(f"FINAL TEST METRICS: {config_name}")
    print("=" * 60)
    print(f"test_loss:        {test_metrics['loss']:.4f}")
    print(f"test_accuracy:    {test_metrics['accuracy']:.4f}")
    print(f"test_bit_acc:     {test_metrics['bit_accuracy']:.4f}")
    print(f"test_seq_acc:     {test_metrics['seq_accuracy']:.4f}")
    print(f"test_bleu:        {test_metrics['bleu'] or 0.0:.2f}")
    print(f"test_rouge_l:     {test_metrics['rouge_l'] or 0.0:.4f}")
    print(f"test_levenshtein: {test_metrics['levenshtein']:.2f}")

    wandb.log({
        "test/loss":          test_metrics["loss"],
        "test/accuracy":      test_metrics["accuracy"],
        "test/bit_accuracy":  test_metrics["bit_accuracy"],
        "test/seq_accuracy":  test_metrics["seq_accuracy"],
        "test/bleu":          test_metrics["bleu"] or 0.0,
        "test/rouge_l":       test_metrics["rouge_l"] or 0.0,
        "test/levenshtein":   test_metrics["levenshtein"],
    })

    # ================================================================
    # 7. Upload to HuggingFace Hub
    # ================================================================
    if training_cfg.hf_repo_id:
        upload_checkpoint_to_hf(
            checkpoint_path, training_cfg.hf_repo_id, config_name
        )

    wandb.finish()

    # Save training curves for this config
    curve_name = f"{config_name}_{training_cfg.run_tag}" if training_cfg.run_tag else config_name
    plot_training_curves(history, curve_name, training_cfg.output_dir)

    # Build memory/speed summary for C1 vs C5 report comparison
    avg_epoch_time = sum(epoch_times) / len(epoch_times)
    test_metrics["peak_gpu_mb"]    = peak_gpu_mb
    test_metrics["epoch_time_sec"] = avg_epoch_time
    
    return test_metrics

def print_final_summary(all_results: dict, training_cfg: TrainingConfig):
    print("\n" + "=" * 80)
    print("FINAL COMPARISON ACROSS ALL CONFIGURATIONS")
    print("=" * 80)

    header = (f"{'Config':<8} {'Loss':>8} {'TokenAcc':>10} "
              f"{'BitAcc':>8} {'SeqAcc':>8} {'BLEU':>8} "
              f"{'ROUGE-L':>9} {'Lev':>8}")
    print(header)
    print("-" * 80)

    for config_name, metrics in all_results.items():
        print(
            f"{config_name:<8} "
            f"{metrics['loss']:>8.4f} "
            f"{metrics['accuracy']:>10.4f} "
            f"{metrics['bit_accuracy']:>8.4f} "
            f"{metrics['seq_accuracy']:>8.4f} "
            f"{(metrics['bleu'] or 0.0):>8.2f} "
            f"{(metrics['rouge_l'] or 0.0):>9.4f} "
            f"{metrics['levenshtein']:>8.2f}"
        )

    # Save JSON and generate ablation plot
    save_results(all_results, training_cfg.output_dir)
    json_path = os.path.join(training_cfg.output_dir, "final_comparison.json")
    if os.path.exists(json_path):
        try:
            with open(json_path, "r") as f:
                full_results = json.load(f)
        except Exception:
            full_results = all_results
    else:
        full_results = all_results
    plot_ablation_comparison(full_results, training_cfg.output_dir)

    # C1 vs C5 memory/speed plot if both are present
    if "C1" in full_results and "C5" in full_results:
        plot_memory_speed_comparison(
            full_results["C1"],
            full_results["C5"],
            training_cfg.output_dir
        )


def overfit_one_batch(training_cfg: TrainingConfig):
    """
    Sanity check: take a single training batch and run many gradient
    steps on just that batch. The loss should drop close to zero and
    accuracy should approach 1.0, proving the model has enough capacity
    to memorize a tiny amount of data and that the training loop
    (loss, masks, backward pass) is wired correctly.

    If the model cannot overfit one batch, there is an architectural
    or data pipeline bug that must be fixed before attempting full
    training runs.

    Args:
        training_cfg: TrainingConfig, config_name determines which
                       architecture and data pipeline to test
    """
    set_seed(training_cfg.seed)
    device      = training_cfg.device
    config_name = training_cfg.config_name

    print("=" * 60)
    print(f"DEBUG: OVERFIT ONE BATCH TEST ({config_name})")
    print("=" * 60)

    train_loader, _, _, src_tokenizer, tgt_tokenizer = get_dataloaders(
        config_name=config_name,
        cipher_path=training_cfg.cipher_path,
        plain_path=training_cfg.plain_path,
        batch_size=training_cfg.batch_size,
        max_seq_len=training_cfg.max_seq_len,
        vocab_size=training_cfg.vocab_size,
        tokenizer_dir=training_cfg.tokenizer_dir,
        seed=training_cfg.seed
    )

    # Grab exactly one batch and reuse it for every step.
    batch = next(iter(train_loader))
    src       = batch["src"].to(device)
    tgt_input = batch["tgt_input"].to(device)
    tgt_label = batch["tgt_label"].to(device)

    print(f"Batch shapes: src={tuple(src.shape)}, "
          f"tgt_input={tuple(tgt_input.shape)}, "
          f"tgt_label={tuple(tgt_label.shape)}")

    if config_name != "C5":
        src_vocab_size = src_tokenizer.vocab_size
        tgt_vocab_size = tgt_tokenizer.vocab_size
        config_fn = getattr(TransformerConfig, config_name)
        model_config = config_fn(
            d_model=training_cfg.d_model,
            num_heads=training_cfg.num_heads,
            num_layers=training_cfg.num_layers,
            d_ff=training_cfg.d_ff,
            dropout=0.0,    # disable dropout for a clean overfit test
            max_seq_len=training_cfg.max_seq_len,
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size
        )
        model = EncoderDecoderTransformer(model_config).to(device)
    else:
        model = ByteLatentTransformer(
            d_model=training_cfg.d_model,
            num_heads=training_cfg.num_heads,
            num_layers=training_cfg.num_layers,
            d_ff=training_cfg.d_ff,
            dropout=0.0,
            d_byte=training_cfg.d_byte,
            byte_vocab_size=260,
            max_seq_len_bytes=training_cfg.max_seq_len,
            num_local_layers=training_cfg.num_local_layers
        ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    pad_id = 0

    model.train()
    print("\nStep | Loss | Accuracy")
    print("-" * 30)

    for step in range(200):
        optimizer.zero_grad()

        if config_name != "C5":
            src_mask = make_src_mask(src, pad_idx=pad_id).to(device)
            tgt_mask = make_tgt_mask(tgt_input, pad_idx=pad_id).to(device)
            logits   = model(src, tgt_input, src_mask, tgt_mask)
            step_tgt_label = tgt_label
        else:
            src_bounds = batch["src_boundaries"].to(device)
            src_num_p  = batch["src_num_patches"].to(device)
            tgt_bounds = batch["tgt_boundaries"].to(device)
            tgt_num_p  = batch["tgt_num_patches"].to(device)
            logits     = model(src, tgt_input, src_bounds, src_num_p, tgt_bounds, tgt_num_p)
            step_tgt_label = tgt_label

        loss = compute_loss(logits, step_tgt_label, pad_id)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 20 == 0 or step == 199:
            accuracy = compute_accuracy(logits, step_tgt_label, pad_id)
            print(f"{step:4d} | {loss.item():.4f} | {accuracy:.4f}")

    final_loss = loss.item()
    print(f"\nFinal loss: {final_loss:.4f}")

    if final_loss < 0.5:
        print("PASSED: model successfully overfit one batch.")
    else:
        print("WARNING: loss did not drop sufficiently.")
        print("Check the architecture, masks, and loss computation for bugs.")
        

def main():
    training_cfg = parse_args()

    if training_cfg.debug:
        overfit_one_batch(training_cfg)
        return

    if training_cfg.config_name == "all":
        all_results = {}
        for cfg_name in ["C1", "C2", "C3", "C4", "C5"]:
            training_cfg.config_name = cfg_name
            test_metrics = train_one_config(training_cfg)
            all_results[cfg_name] = test_metrics
        print_final_summary(all_results, training_cfg)
    else:
        test_metrics = train_one_config(training_cfg)
        print_final_summary({training_cfg.config_name: test_metrics}, training_cfg)


if __name__ == "__main__":
    main()