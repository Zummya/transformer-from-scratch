import numpy as np
import pickle
import json
import os
import torch
from dataset import load_raw_data, bits_to_bytes, text_to_bytes, chunk_aligned_pairs

class BigramEntropyEstimator:
    """
    Empirical Bigram Markov Model for estimating next-byte Shannon entropy.
    H(next_byte | current_byte) is computed directly from training corpus transition statistics.
    """
    def __init__(self, vocab_size: int = 260, alpha: float = 1.0):
        self.vocab_size = vocab_size
        self.alpha = alpha
        self.counts = np.zeros((vocab_size, vocab_size), dtype=np.float64)
        self.probs = np.zeros((vocab_size, vocab_size), dtype=np.float64)
        self.entropy_table = np.zeros(vocab_size, dtype=np.float64)
        self._is_fit = False

    def fit(self, byte_sequences: list[list[int]]):
        """Fit bigram transition counts on corpus byte sequences."""
        self.counts.fill(0.0)
        for seq in byte_sequences:
            for i in range(len(seq) - 1):
                c_curr = seq[i]
                c_next = seq[i + 1]
                if 0 <= c_curr < self.vocab_size and 0 <= c_next < self.vocab_size:
                    self.counts[c_curr, c_next] += 1.0

        # Row normalization with Laplace smoothing
        smoothed = self.counts + self.alpha
        self.probs = smoothed / smoothed.sum(axis=1, keepdims=True)

        # Compute Shannon entropy H(b_t) for each byte ID:
        # H(b_t) = -sum_j P(j | b_t) * log2(P(j | b_t))
        log_probs = np.log2(np.clip(self.probs, 1e-12, 1.0))
        self.entropy_table = -np.sum(self.probs * log_probs, axis=1)
        self._is_fit = True

    def get_entropy(self, byte_id: int) -> float:
        if not self._is_fit or byte_id >= self.vocab_size or byte_id < 0:
            return 0.0
        return float(self.entropy_table[byte_id])

    def save(self, path: str):
        np.save(path, self.probs)

    def load(self, path: str):
        self.probs = np.load(path)
        log_probs = np.log2(np.clip(self.probs, 1e-12, 1.0))
        self.entropy_table = -np.sum(self.probs * log_probs, axis=1)
        self._is_fit = True


class DynamicBoundarySegmenter:
    """
    Segments byte sequences into variable-length patches using entropy thresholding
    and length boundary constraints (P_min=2, P_max=8).
    """
    def __init__(
        self,
        estimator: BigramEntropyEstimator,
        threshold: float,
        min_patch_size: int = 2,
        max_patch_size: int = 8,
        pad_id: int = 0,
        bos_id: int = 1,
        eos_id: int = 2
    ):
        self.estimator = estimator
        self.threshold = threshold
        self.min_patch_size = min_patch_size
        self.max_patch_size = max_patch_size
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id

    def segment_sequence(self, byte_ids: list[int]) -> list[int]:
        """
        Returns the list of start indices for each patch in byte_ids.
        E.g., [0, 4, 7, 12, ...]
        """
        if not byte_ids:
            return [0]

        boundaries = [0]
        n = len(byte_ids)

        for t in range(1, n):
            curr_len = t - boundaries[-1]
            prev_b = byte_ids[t - 1]
            curr_b = byte_ids[t]

            # Enforce special token boundary
            if prev_b in (self.bos_id, self.eos_id, self.pad_id) or curr_b == self.pad_id:
                if curr_len >= 1:
                    boundaries.append(t)
            elif curr_len >= self.max_patch_size:
                boundaries.append(t)
            elif curr_len >= self.min_patch_size:
                if self.estimator.get_entropy(prev_b) > self.threshold:
                    boundaries.append(t)

        return boundaries


def calibrate_threshold(
    estimator: BigramEntropyEstimator,
    byte_sequences: list[list[int]],
    target_avg_patch_size: float = 4.0,
    min_patch_size: int = 2,
    max_patch_size: int = 8,
    num_iters: int = 25
) -> tuple[float, float]:
    """
    Binary search for threshold tau to achieve target average patch size.
    Returns: (best_threshold, achieved_mean_patch_size)
    """
    low, high = 0.1, 10.0
    best_tau = 4.0
    best_diff = float('inf')
    best_mean_len = 4.0

    for _ in range(num_iters):
        mid = (low + high) / 2.0
        segmenter = DynamicBoundarySegmenter(
            estimator, mid, min_patch_size, max_patch_size
        )

        total_bytes = 0
        total_patches = 0
        for seq in byte_sequences:
            if not seq:
                continue
            bounds = segmenter.segment_sequence(seq)
            total_bytes += len(seq)
            total_patches += len(bounds)

        mean_len = total_bytes / max(1, total_patches)
        diff = abs(mean_len - target_avg_patch_size)

        if diff < best_diff:
            best_diff = diff
            best_tau = mid
            best_mean_len = mean_len

        # If mean patch size is too small, threshold is too low (splitting too aggressively)
        # We need to increase threshold to make fewer splits (longer patches)
        if mean_len < target_avg_patch_size:
            low = mid
        else:
            high = mid

    return best_tau, best_mean_len


def precompute_dataset_boundaries(
    cipher_path: str = '../data/brown_cipher.txt',
    plain_path: str = '../data/brown_plain.txt',
    output_pkl_path: str = '../checkpoints_v4/boundaries.pkl',
    output_stats_path: str = '../checkpoints_v4/entropy_stats.json',
    byte_offset: int = 4,
    target_avg_patch_size: float = 4.0,
    seed: int = 42,
    chunk_size_bytes: int = 192
):
    """
    Fit bigram estimator on training bytes, calibrate threshold, and compute boundaries
    for train, val, and test splits.
    """
    os.makedirs(os.path.dirname(output_pkl_path), exist_ok=True)
    pairs = load_raw_data(cipher_path, plain_path)

    import random
    rng = random.Random(seed)
    indices = list(range(len(pairs)))
    rng.shuffle(indices)

    train_idx = indices[:4000]
    val_idx   = indices[4000:4500]
    test_idx  = indices[4500:5000]

    splits = {
        'train': [pairs[i] for i in train_idx],
        'val':   [pairs[i] for i in val_idx],
        'test':  [pairs[i] for i in test_idx]
    }

    if chunk_size_bytes is not None and chunk_size_bytes > 0:
        print(f"Chunking entropy splits into aligned {chunk_size_bytes}-byte slices...")
        splits['train'] = chunk_aligned_pairs(splits['train'], chunk_size_bytes=chunk_size_bytes)
        splits['val']   = chunk_aligned_pairs(splits['val'],   chunk_size_bytes=chunk_size_bytes)
        splits['test']  = chunk_aligned_pairs(splits['test'],  chunk_size_bytes=chunk_size_bytes)
        print(f"Chunked entropy split counts: {len(splits['train'])} train / {len(splits['val'])} val / {len(splits['test'])} test")

    def to_ids(pair_list):
        src_list = []
        tgt_list = []
        for c_str, p_str in pair_list:
            c_bytes = [b + byte_offset for b in bits_to_bytes(c_str)]
            p_bytes = [1] + [b + byte_offset for b in text_to_bytes(p_str)] + [2]
            src_list.append(c_bytes)
            tgt_list.append(p_bytes)
        return src_list, tgt_list

    train_src, train_tgt = to_ids(splits['train'])
    val_src,   val_tgt   = to_ids(splits['val'])
    test_src,  test_tgt  = to_ids(splits['test'])

    src_estimator = BigramEntropyEstimator(vocab_size=260)
    tgt_estimator = BigramEntropyEstimator(vocab_size=260)

    src_estimator.fit(train_src)
    tgt_estimator.fit(train_tgt)

    src_tau, src_mean_len = calibrate_threshold(src_estimator, train_src, target_avg_patch_size)
    tgt_tau, tgt_mean_len = calibrate_threshold(tgt_estimator, train_tgt, target_avg_patch_size)

    print(f'Source calibrated tau: {src_tau:.4f} (Achieved train mean patch len: {src_mean_len:.2f})')
    print(f'Target calibrated tau: {tgt_tau:.4f} (Achieved train mean patch len: {tgt_mean_len:.2f})')

    src_segmenter = DynamicBoundarySegmenter(src_estimator, src_tau)
    tgt_segmenter = DynamicBoundarySegmenter(tgt_estimator, tgt_tau)

    boundaries_data = {}
    for split_name, (src_data, tgt_data) in [
        ('train', (train_src, train_tgt)),
        ('val',   (val_src, val_tgt)),
        ('test',  (test_src, test_tgt))
    ]:
        src_bounds = [src_segmenter.segment_sequence(s) for s in src_data]
        tgt_bounds = [tgt_segmenter.segment_sequence(t) for t in tgt_data]
        boundaries_data[split_name] = {
            'src_boundaries': src_bounds,
            'tgt_boundaries': tgt_bounds
        }

    with open(output_pkl_path, 'wb') as f:
        pickle.dump(boundaries_data, f)
    print(f'Boundaries saved successfully to {output_pkl_path}')

    # Save fitted estimators for inference dynamic segmentation
    tgt_estimator_path = os.path.join(os.path.dirname(output_pkl_path), 'tgt_estimator_probs.npy')
    src_estimator_path = os.path.join(os.path.dirname(output_pkl_path), 'src_estimator_probs.npy')
    tgt_estimator.save(tgt_estimator_path)
    src_estimator.save(src_estimator_path)
    print(f'Fitted entropy estimators saved to {tgt_estimator_path} and {src_estimator_path}')

    stats = {
        'src_calibrated_threshold': src_tau,
        'src_train_mean_patch_length': src_mean_len,
        'tgt_calibrated_threshold': tgt_tau,
        'tgt_train_mean_patch_length': tgt_mean_len,
        'target_avg_patch_size': target_avg_patch_size,
        'min_patch_size': 2,
        'max_patch_size': 8
    }
    with open(output_stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)
    print(f'Stats saved successfully to {output_stats_path}')

    return stats

if __name__ == '__main__':
    precompute_dataset_boundaries(
        cipher_path='/home/trisanu2/ANLP_sami/assignment1/data/brown_cipher.txt',
        plain_path='/home/trisanu2/ANLP_sami/assignment1/data/brown_plain.txt',
        output_pkl_path='/home/trisanu2/ANLP_sami/assignment1/checkpoints_v4/boundaries.pkl',
        output_stats_path='/home/trisanu2/ANLP_sami/assignment1/checkpoints_v4/entropy_stats.json',
        chunk_size_bytes=192
    )
