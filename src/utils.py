import torch
import numpy as np
import os
import json
import matplotlib.pyplot as plt
import sacrebleu
from rouge_score import rouge_scorer
import Levenshtein

# utils.py
#
# Evaluation metrics and plotting utilities for the ablation study.
# All metric functions operate on plain Python lists of strings
# (decoded predictions and references) so they are model-agnostic
# and work identically for C1-C4 (subword) and C5 (byte-level).


# ================================================================
# CORE METRICS
# ================================================================

def compute_bit_level_accuracy(predictions: list, references: list) -> float:
    """
    Bit-level accuracy: fraction of individual bits that match between
    predicted and reference plaintext strings.

    Both strings are first UTF-8 encoded to bytes, then each byte is
    expanded to its 8-bit binary representation. Comparison is done
    bit by bit, zero-padded to the longer of the two sequences.

    This directly measures the assignment's primary metric:
    "percentage of exact bit matches."

    Args:
        predictions: list of predicted plaintext strings
        references:  list of reference plaintext strings

    Returns:
        float in [0, 1], fraction of bits that match
    """
    total_bits   = 0
    correct_bits = 0

    for pred, ref in zip(predictions, references):
        pred_bytes = pred.encode("utf-8")
        ref_bytes  = ref.encode("utf-8")

        # Convert bytes to flat bit arrays
        pred_bits = []
        for byte in pred_bytes:
            for bit_pos in range(7, -1, -1):
                pred_bits.append((byte >> bit_pos) & 1)

        ref_bits = []
        for byte in ref_bytes:
            for bit_pos in range(7, -1, -1):
                ref_bits.append((byte >> bit_pos) & 1)

        # Pad shorter sequence with zeros for fair comparison
        max_len = max(len(pred_bits), len(ref_bits))
        pred_bits.extend([0] * (max_len - len(pred_bits)))
        ref_bits.extend( [0] * (max_len - len(ref_bits)))

        for pb, rb in zip(pred_bits, ref_bits):
            correct_bits += int(pb == rb)
            total_bits   += 1

    if total_bits == 0:
        return 0.0
    return correct_bits / total_bits


def compute_sequence_accuracy(predictions: list, references: list) -> float:
    """
    Sequence accuracy: fraction of examples where the predicted string
    exactly matches the reference string (character for character).

    This is the strictest possible metric — partial credit is zero.
    Measures "percentage of sequences that are perfectly reconstructed."

    Args:
        predictions: list of predicted plaintext strings
        references:  list of reference plaintext strings

    Returns:
        float in [0, 1], fraction of perfectly reconstructed sequences
    """
    if not predictions:
        return 0.0

    exact_matches = sum(
        1 for pred, ref in zip(predictions, references)
        if pred == ref
    )
    return exact_matches / len(predictions)


def compute_levenshtein(predictions: list, references: list) -> float:
    """
    Average character-level Levenshtein edit distance between
    predicted and reference strings.

    Lower is better. A perfect prediction has distance 0.

    Args:
        predictions: list of predicted plaintext strings
        references:  list of reference plaintext strings

    Returns:
        float, mean edit distance across all examples
    """
    if not predictions:
        return 0.0

    distances = [
        Levenshtein.distance(pred, ref)
        for pred, ref in zip(predictions, references)
    ]
    return sum(distances) / len(distances)


def compute_bleu(predictions: list, references: list) -> float:
    """
    Corpus-level BLEU score via sacrebleu.
    Should only be called for tokenized models (C1-C4), not C5.

    Args:
        predictions: list of predicted plaintext strings
        references:  list of reference plaintext strings

    Returns:
        float, BLEU score in [0, 100]
    """
    if not predictions:
        return 0.0

    bleu = sacrebleu.corpus_bleu(predictions, [references])
    return bleu.score


def compute_rouge_l(predictions: list, references: list) -> float:
    """
    Average ROUGE-L F1 score across all examples.
    Should only be called for tokenized models (C1-C4), not C5.

    Args:
        predictions: list of predicted plaintext strings
        references:  list of reference plaintext strings

    Returns:
        float in [0, 1], mean ROUGE-L F1
    """
    if not predictions:
        return 0.0

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = [
        scorer.score(ref, pred)["rougeL"].fmeasure
        for pred, ref in zip(predictions, references)
    ]
    return sum(scores) / len(scores)


def compute_all_metrics(
    predictions: list,
    references:  list,
    config_name: str
) -> dict:
    """
    Compute the full set of evaluation metrics required by the assignment.

    For C1-C4 (tokenized): all metrics including BLEU and ROUGE-L.
    For C5 (byte/token-free): bit-level, sequence accuracy, Levenshtein
    only (BLEU/ROUGE excluded per assignment spec).

    Args:
        predictions: list of predicted plaintext strings
        references:  list of reference plaintext strings
        config_name: "C1" through "C5"

    Returns:
        dict with keys:
            bit_accuracy    - float [0,1]
            sequence_accuracy - float [0,1]
            levenshtein     - float (lower is better)
            bleu            - float [0,100] or None for C5
            rouge_l         - float [0,1]   or None for C5
    """
    metrics = {
        "bit_accuracy":       compute_bit_level_accuracy(predictions, references),
        "sequence_accuracy":  compute_sequence_accuracy(predictions, references),
        "levenshtein":        compute_levenshtein(predictions, references),
        "bleu":               None,
        "rouge_l":            None,
    }

    metrics["bleu"]    = compute_bleu(predictions, references)
    metrics["rouge_l"] = compute_rouge_l(predictions, references)

    return metrics


# ================================================================
# PLOTTING
# ================================================================

def plot_training_curves(
    history:    dict,
    config_name: str,
    output_dir:  str
):
    """
    Plot and save training/validation loss and accuracy curves
    for a single configuration.

    Args:
        history:     dict with keys:
                       train_loss, val_loss     - list of floats (one per epoch)
                       train_accuracy, val_accuracy - list of floats
        config_name: e.g. "C1"
        output_dir:  directory to save the PNG file
    """
    os.makedirs(output_dir, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Loss curve
    ax1.plot(epochs, history["train_loss"], label="Train Loss",      color="steelblue")
    ax1.plot(epochs, history["val_loss"],   label="Val Loss",        color="orange")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title(f"{config_name} — Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy curve
    ax2.plot(epochs, history["train_accuracy"], label="Train Accuracy", color="steelblue")
    ax2.plot(epochs, history["val_accuracy"],   label="Val Accuracy",   color="orange")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Token Accuracy")
    ax2.set_title(f"{config_name} — Token Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{config_name}_training_curves.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Training curves saved to {save_path}")


def plot_ablation_comparison(
    all_results: dict,
    output_dir:  str
):
    """
    Plot a side-by-side bar chart comparing all five configurations
    across the four primary metrics for the ablation study section
    of the report.

    Args:
        all_results: dict mapping config_name -> metrics dict
                     (output of compute_all_metrics)
        output_dir:  directory to save the PNG file
    """
    os.makedirs(output_dir, exist_ok=True)

    # Standard order C1 through C5 if available
    standard_order = ["C1", "C2", "C3", "C4", "C5"]
    configs = [c for c in standard_order if c in all_results] + [c for c in all_results if c not in standard_order]

    # Metrics to plot and their display properties
    metric_specs = [
        ("bit_accuracy",  "Bit-Level Accuracy",   True),   # higher is better
        ("seq_accuracy",  "Sequence Accuracy",    True),   # matches json key
        ("levenshtein",   "Levenshtein Distance", False),  # lower is better
        ("bleu",          "BLEU Score",           True),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]

    for ax, (metric_key, metric_label, higher_better) in zip(axes, metric_specs):
        values = []
        for cfg in configs:
            v = all_results[cfg].get(metric_key)
            if v is None and metric_key == "seq_accuracy":
                v = all_results[cfg].get("sequence_accuracy")
            values.append(v if v is not None else 0.0)

        bars = ax.bar(configs, values, color=colors[:len(configs)], 
                      edgecolor="white", linewidth=0.5)

        # Annotate bars with their values
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(values) * 0.01,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=8
            )

        ax.set_title(metric_label, fontsize=11, fontweight="bold")
        ax.set_ylabel(metric_label)
        ax.set_xlabel("Configuration")
        direction = "↑ higher better" if higher_better else "↓ lower better"
        ax.set_xlabel(f"Configuration\n({direction})", fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_ylim(0, max(values) * 1.15 if max(values) > 0 else 1.0)

    plt.suptitle(
        "Ablation Study: C1–C5 Metric Comparison",
        fontsize=13, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    save_path = os.path.join(output_dir, "ablation_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Ablation comparison chart saved to {save_path}")


def plot_memory_speed_comparison(
    c1_metrics: dict,
    c5_metrics: dict,
    output_dir: str
):
    """
    Plot a focused comparison of C1 vs C5 on memory and speed,
    as specifically required by the assignment's BLT benchmarking section.

    Args:
        c1_metrics: dict with keys peak_gpu_mb, epoch_time_sec
        c5_metrics: dict with keys peak_gpu_mb, epoch_time_sec
        output_dir: directory to save the PNG file
    """
    os.makedirs(output_dir, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))

    configs = ["C1 (Subword)", "C5 (BLT)"]
    colors  = ["#4C72B0", "#8172B2"]

    # Peak GPU memory
    mem_vals = [c1_metrics.get("peak_gpu_mb", 0),
                c5_metrics.get("peak_gpu_mb", 0)]
    ax1.bar(configs, mem_vals, color=colors, edgecolor="white")
    ax1.set_title("Peak GPU Memory (MB)")
    ax1.set_ylabel("MB")
    ax1.grid(True, axis="y", alpha=0.3)
    for i, v in enumerate(mem_vals):
        ax1.text(i, v + max(mem_vals)*0.01, f"{v:.0f}", ha="center", fontsize=9)

    # Epoch time
    time_vals = [c1_metrics.get("epoch_time_sec", 0),
                 c5_metrics.get("epoch_time_sec", 0)]
    ax2.bar(configs, time_vals, color=colors, edgecolor="white")
    ax2.set_title("Avg Epoch Time (seconds)")
    ax2.set_ylabel("Seconds")
    ax2.grid(True, axis="y", alpha=0.3)
    for i, v in enumerate(time_vals):
        ax2.text(i, v + max(time_vals)*0.01, f"{v:.1f}", ha="center", fontsize=9)

    plt.suptitle("C1 vs C5: Memory & Speed Tradeoff",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    save_path = os.path.join(output_dir, "c1_vs_c5_memory_speed.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Memory/speed comparison saved to {save_path}")


# ================================================================
# RESULTS PERSISTENCE
# ================================================================

def save_results(results: dict, output_dir: str, filename: str = "final_comparison.json"):
    """
    Save (or update) the results dictionary to a JSON file.
    Merges with any existing results so single-config runs accumulate.

    Args:
        results:    dict mapping config_name -> metrics dict
        output_dir: directory to save to
        filename:   JSON filename
    """
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)

    existing = {}
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                existing = json.load(f)
        except Exception:
            existing = {}

    existing.update(results)

    with open(path, "w") as f:
        json.dump(existing, f, indent=2)

    print(f"Results saved to {path}")