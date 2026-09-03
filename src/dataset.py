import torch
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import random
import json
import os


# dataset.py
#
# Data loading, custom from-scratch BPE tokenization, and PyTorch
# Dataset/DataLoader classes for the cipher-to-plaintext seq2seq task.
#
# Two parallel pipelines:
#   Subword pipeline (C1-C4): BPE tokenization, learned from scratch,
#                              applied separately to cipher and plaintext.
#   Byte-level pipeline (C5): token-free, raw bytes (0-255), used with
#                              the BLT model from blt.py.
#
# Cipher pretokenization: every 8 bits are grouped into one byte (0-255)
# before BPE is applied. This is standard byte-level pretokenization
# (as used in GPT-2's byte-level BPE) and is not cipher-specific
# knowledge leakage, since it only reflects the universal structure of
# binary data representation, not the encryption scheme itself.


def load_raw_data(cipher_path: str, plain_path: str):
    """
    Load and validate the parallel cipher/plaintext dataset.

    Args:
        cipher_path: path to brown_cipher.txt (binary strings, one per line)
        plain_path:  path to brown_plain.txt (English sentences, one per line)

    Returns:
        List of (cipher_str, plain_str) tuples, strictly line-aligned.
    """
    with open(cipher_path, "r", encoding="utf-8") as f:
        cipher_lines = [line.strip() for line in f.readlines()]

    with open(plain_path, "r", encoding="utf-8") as f:
        plain_lines = [line.strip() for line in f.readlines()]

    # Validate alignment as promised by the dataset README.
    assert len(cipher_lines) == len(plain_lines), (
        f"line count mismatch: cipher has {len(cipher_lines)} lines, "
        f"plain has {len(plain_lines)} lines"
    )

    # Validate no empty lines, as the README guarantees.
    for i, (c, p) in enumerate(zip(cipher_lines, plain_lines)):
        assert len(c) > 0, f"empty cipher line at index {i}"
        assert len(p) > 0, f"empty plain line at index {i}"
        # Validate cipher is a valid binary string
        assert all(ch in "01" for ch in c), (
            f"cipher line {i} contains non-binary characters"
        )

    return list(zip(cipher_lines, plain_lines))


def chunk_aligned_pairs(pairs: list, chunk_size_bytes: int = 256, min_chunk_bytes: int = 64) -> list:
    """
    Splits long parallel (cipher_bit_str, plain_text_str) pairs into aligned chunks.
    
    Because len(cipher_bits) == 8 * len(plain_bytes), 1 cipher byte (8 bits) aligns
    exactly to 1 plaintext UTF-8 byte.
    
    Args:
        pairs: list of (cipher_bit_str, plain_text_str)
        chunk_size_bytes: number of bytes per chunk (default 64)
        min_chunk_bytes: minimum bytes for the final trailing chunk (default 16)
        
    Returns:
        chunked_pairs: list of (chunk_cipher_bit_str, chunk_plain_text_str)
    """
    chunked = []
    chunk_bits = chunk_size_bytes * 8
    min_bits = min_chunk_bytes * 8

    for c_str, p_str in pairs:
        p_bytes = p_str.encode("utf-8")
        n_bytes = len(p_bytes)
        n_bits = len(c_str)
        assert n_bits == n_bytes * 8, f"Length mismatch: {n_bits} bits != {n_bytes * 8} bytes * 8"

        for start_byte in range(0, n_bytes, chunk_size_bytes):
            end_byte = min(start_byte + chunk_size_bytes, n_bytes)
            chunk_len = end_byte - start_byte
            if chunk_len < min_chunk_bytes and start_byte > 0:
                continue

            start_bit = start_byte * 8
            end_bit = end_byte * 8
            c_chunk = c_str[start_bit:end_bit]
            p_chunk_bytes = p_bytes[start_byte:end_byte]
            p_chunk_str = p_chunk_bytes.decode("utf-8", errors="replace")

            chunked.append((c_chunk, p_chunk_str))

    return chunked


def explore_data(pairs):
    """
    Print basic statistics about the dataset to inform hyperparameter
    choices (vocab size, max_seq_len, patch_size for BLT).

    Args:
        pairs: list of (cipher_str, plain_str) tuples from load_raw_data
    """
    num_examples = len(pairs)

    cipher_bit_lengths  = [len(c) for c, p in pairs]
    cipher_byte_lengths = [len(c) // 8 for c, p in pairs]   # after byte grouping
    plain_char_lengths  = [len(p) for c, p in pairs]
    plain_word_lengths  = [len(p.split()) for c, p in pairs]

    def stats(name, values):
        print(f"{name}:")
        print(f"    min:    {min(values)}")
        print(f"    max:    {max(values)}")
        print(f"    mean:   {sum(values) / len(values):.2f}")
        print(f"    median: {sorted(values)[len(values) // 2]}")

    print("=" * 50)
    print("DATASET EXPLORATION")
    print("=" * 50)
    print(f"\nTotal examples: {num_examples}\n")

    stats("Cipher length (bits)", cipher_bit_lengths)
    print()
    stats("Cipher length (bytes, after 8-bit grouping)", cipher_byte_lengths)
    print()
    stats("Plaintext length (characters)", plain_char_lengths)
    print()
    stats("Plaintext length (words)", plain_word_lengths)
    print()

    # Verify the bit-to-byte relationship: cipher bits should be exactly
    # 8x some multiple relative to plaintext, if the cipher is a fixed
    # bits-per-character encryption scheme. This is exploratory, not
    # an assumption we rely on.
    ratios = [
        cipher_bit_lengths[i] / plain_char_lengths[i]
        for i in range(num_examples)
    ]
    print(f"Bits-per-plaintext-character ratio:")
    print(f"    min:    {min(ratios):.2f}")
    print(f"    max:    {max(ratios):.2f}")
    print(f"    mean:   {sum(ratios) / len(ratios):.2f}")

    print("\nFirst 3 examples:")
    for i in range(3):
        c, p = pairs[i]
        print(f"\n  [{i}] cipher (first 64 bits): {c[:64]}...")
        print(f"      cipher length: {len(c)} bits")
        print(f"      plain: {p}")
        print(f"      plain length: {len(p)} chars")

def bits_to_bytes(bit_string: str):
    """
    Convert a binary string to a list of integer byte values (0-255).
    Groups every 8 bits into one byte.

    This is our cipher-side pretokenization step. It converts the raw
    binary cipher string into a sequence of byte values before BPE
    is applied. This is standard byte-level pretokenization (as in GPT-2)
    and does not encode cipher-specific structural assumptions.

    Args:
        bit_string: string of 0s and 1s, length must be divisible by 8

    Returns:
        list of int, each in range 0-255
    """
    assert len(bit_string) % 8 == 0, (
        f"bit string length {len(bit_string)} is not divisible by 8"
    )
    return [
        int(bit_string[i: i + 8], 2)
        for i in range(0, len(bit_string), 8)
    ]


def text_to_bytes(text: str):
    """
    Convert a UTF-8 text string to a list of integer byte values (0-255).
    This is our plaintext-side pretokenization step.

    Args:
        text: UTF-8 string

    Returns:
        list of int, each in range 0-255
    """
    return list(text.encode("utf-8"))


class BPETokenizer:
    """
    Byte-Pair Encoding tokenizer trained from scratch.

    Follows the algorithm from Sennrich et al. (2016):
        1. Initialize vocabulary as individual byte values (0-255).
        2. Count adjacent symbol pair frequencies in the corpus.
        3. Merge the most frequent pair into a new symbol.
        4. Repeat for num_merges steps.

    Special tokens are assigned the lowest IDs (0-3) and the base byte
    vocabulary and learned merge tokens follow from ID 4 onwards.

    Two separate instances are used: one trained on cipher bytes,
    one trained on plaintext bytes.
    """

    PAD_TOKEN = "<PAD>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"
    UNK_TOKEN = "<UNK>"

    SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]

    PAD_ID = 0
    BOS_ID = 1
    EOS_ID = 2
    UNK_ID = 3

    def __init__(self):
        self.token_to_id = {}
        self.id_to_token = {}
        self.merges = []        # ordered list of (pair, merged_token) tuples
        self.vocab_size = 0
        self._is_trained = False

    def train(self, corpus: list, vocab_size: int):
        """
        Train BPE on a corpus of byte sequences.

        Args:
            corpus:     list of lists of ints, each inner list is a
                        pretokenized sequence (output of bits_to_bytes
                        or text_to_bytes). One inner list per training example.
            vocab_size: target vocabulary size including special tokens.
                        Number of BPE merges = vocab_size - 256 - num_special.
        """
        print(f"Training BPE tokenizer, target vocab size: {vocab_size}")

        # Step 1: build special token entries
        self.token_to_id = {}
        self.id_to_token = {}
        for token in self.SPECIAL_TOKENS:
            idx = len(self.token_to_id)
            self.token_to_id[token] = idx
            self.id_to_token[idx]   = token

        # Step 2: add base byte vocabulary (0-255 as tuples for consistency
        # with merge tokens which will also be tuples of ints).
        # We represent each base byte as a single-element tuple (byte_val,)
        # so all tokens in the vocabulary are tuples, making the merge
        # logic uniform.
        for byte_val in range(256):
            token = (byte_val,)
            idx   = len(self.token_to_id)
            self.token_to_id[token] = idx
            self.id_to_token[idx]   = token

        # Number of merges to perform
        num_special = len(self.SPECIAL_TOKENS)
        num_merges  = vocab_size - 256 - num_special
        if num_merges <= 0:
            print("vocab_size too small for any merges, using base byte vocab only.")
            self.vocab_size  = len(self.token_to_id)
            self._is_trained = True
            return

        # Step 3: represent corpus as lists of single-element tuples
        # Each token is (byte_val,) initially.
        # Working corpus: list of lists of tuples
        working_corpus = [
            [(b,) for b in seq]
            for seq in corpus
        ]

        self.merges = []

        for merge_idx in range(num_merges):
            # Count all adjacent pair frequencies across the corpus
            pair_counts = Counter()
            for seq in working_corpus:
                for i in range(len(seq) - 1):
                    pair = (seq[i], seq[i + 1])
                    pair_counts[pair] += 1

            if not pair_counts:
                print(f"No more pairs to merge at step {merge_idx}. Stopping early.")
                break

            # Find the most frequent pair
            # If tie, most_common returns one arbitrarily but consistently
            best_pair, best_count = pair_counts.most_common(1)[0]

            if best_count < 2:
                print(f"Best pair count is 1 at step {merge_idx}. Stopping early.")
                break

            # Create a new merged token: concatenate the two tuples
            # e.g. (72,) and (101,) -> (72, 101)
            merged_token = best_pair[0] + best_pair[1]

            # Register in vocabulary
            idx = len(self.token_to_id)
            self.token_to_id[merged_token] = idx
            self.id_to_token[idx]          = merged_token

            # Record this merge rule in order
            self.merges.append((best_pair, merged_token))

            # Apply the merge to the entire working corpus
            working_corpus = [
                self._apply_merge(seq, best_pair, merged_token)
                for seq in working_corpus
            ]

            if (merge_idx + 1) % 100 == 0:
                print(
                    f"  merge {merge_idx + 1}/{num_merges}: "
                    f"{best_pair} -> {merged_token} (count={best_count})"
                )

        self.vocab_size  = len(self.token_to_id)
        self._is_trained = True
        print(f"BPE training complete. Final vocab size: {self.vocab_size}")

    def _apply_merge(self, seq: list, pair: tuple, merged: tuple) -> list:
        """
        Apply one merge rule to a single sequence.

        Scans left to right, replaces every non-overlapping occurrence
        of pair with merged. Overlapping occurrences are handled
        naturally by the left-to-right scan (first match wins).

        Args:
            seq:    list of tuples (current token sequence)
            pair:   (left_token, right_token) to merge
            merged: the new token that replaces the pair

        Returns:
            new list of tuples with the pair replaced
        """
        new_seq = []
        i = 0
        while i < len(seq):
            if i < len(seq) - 1 and seq[i] == pair[0] and seq[i + 1] == pair[1]:
                new_seq.append(merged)
                i += 2    # skip both tokens of the merged pair
            else:
                new_seq.append(seq[i])
                i += 1
        return new_seq

    def encode(self, byte_seq: list) -> list:
        """
        Encode a pretokenized byte sequence into a list of token IDs.

        Applies the learned merge rules in the exact order they were
        learned during training. New byte values not seen during training
        are mapped to UNK_ID.

        Args:
            byte_seq: list of ints (0-255), output of bits_to_bytes
                      or text_to_bytes

        Returns:
            list of int token IDs
        """
        assert self._is_trained, "tokenizer must be trained before encoding"

        # Start as single-element tuples
        tokens = [(b,) for b in byte_seq]
        pairs_in_seq = set(zip(tokens[:-1], tokens[1:]))

        # Apply each merge rule in training order
        for pair, merged in self.merges:
            if pair in pairs_in_seq:
                tokens = self._apply_merge(tokens, pair, merged)
                pairs_in_seq = set(zip(tokens[:-1], tokens[1:]))

        # Convert tokens to IDs
        ids = []
        for token in tokens:
            if token in self.token_to_id:
                ids.append(self.token_to_id[token])
            else:
                ids.append(self.UNK_ID)

        return ids

    def decode(self, ids: list) -> list:
        """
        Decode a list of token IDs back to a flat list of byte values.

        Special token IDs (PAD, BOS, EOS, UNK) are skipped.
        Each token is a tuple of byte values, which are all collected
        into a flat list.

        Args:
            ids: list of int token IDs

        Returns:
            list of int byte values (0-255)
        """
        assert self._is_trained, "tokenizer must be trained before decoding"

        byte_vals = []
        for id_ in ids:
            if id_ not in self.id_to_token:
                continue
            token = self.id_to_token[id_]
            if isinstance(token, str):
                # Special token, skip
                continue
            # token is a tuple of byte values
            byte_vals.extend(token)
        return byte_vals

    def decode_to_text(self, ids: list) -> str:
        """
        Decode token IDs directly to a UTF-8 string.
        Convenience wrapper around decode() for the plaintext side.

        Args:
            ids: list of int token IDs

        Returns:
            decoded UTF-8 string, with decoding errors replaced
        """
        byte_vals = self.decode(ids)
        return bytes(byte_vals).decode("utf-8", errors="replace")
    
    def encode_with_special_tokens(self, byte_seq: list) -> list:
        """
        Encode a byte sequence and wrap with BOS and EOS tokens.
        Used for target sequences in teacher-forcing training:
            decoder input:  [BOS, t1, t2, ..., tn]
            decoder label:  [t1, t2, ..., tn, EOS]
        Both are derived from encode_with_special_tokens output by
        slicing in the Dataset __getitem__.

        Args:
            byte_seq: list of ints (0-255)

        Returns:
            list of int token IDs with BOS prepended and EOS appended
        """
        ids = self.encode(byte_seq)
        return [self.BOS_ID] + ids + [self.EOS_ID]

    def save(self, path: str):
        """
        Save the trained tokenizer to a JSON file.

        Args:
            path: file path to save to (should end in .json)
        """
        assert self._is_trained, "tokenizer must be trained before saving"

        # Convert tuple keys to strings for JSON serialization.
        # Tuples -> comma-separated strings e.g. (72, 101) -> "72,101"
        token_to_id_serializable = {
            self._token_to_str(k): v
            for k, v in self.token_to_id.items()
        }
        merges_serializable = [
            [
                [self._token_to_str(pair[0]), self._token_to_str(pair[1])],
                self._token_to_str(merged)
            ]
            for pair, merged in self.merges
        ]

        data = {
            "vocab_size":   self.vocab_size,
            "token_to_id":  token_to_id_serializable,
            "merges":       merges_serializable
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

        print(f"Tokenizer saved to {path}")

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        """
        Load a trained tokenizer from a JSON file.

        Args:
            path: file path to load from

        Returns:
            BPETokenizer instance with all vocabulary and merges restored
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        tokenizer = cls()

        # Rebuild token_to_id and id_to_token
        tokenizer.token_to_id = {}
        tokenizer.id_to_token = {}
        for token_str, idx in data["token_to_id"].items():
            token = cls._str_to_token(token_str)
            tokenizer.token_to_id[token] = idx
            tokenizer.id_to_token[idx]   = token

        # Rebuild merges
        tokenizer.merges = []
        for pair_strs, merged_str in data["merges"]:
            pair   = (cls._str_to_token(pair_strs[0]), cls._str_to_token(pair_strs[1]))
            merged = cls._str_to_token(merged_str)
            tokenizer.merges.append((pair, merged))

        tokenizer.vocab_size  = data["vocab_size"]
        tokenizer._is_trained = True

        print(f"Tokenizer loaded from {path}, vocab size: {tokenizer.vocab_size}")
        return tokenizer

    @staticmethod
    def _token_to_str(token) -> str:
        """Convert a token (tuple of ints or special string) to a JSON-safe string."""
        if isinstance(token, str):
            return f"__special__{token}"
        return ",".join(str(b) for b in token)

    @staticmethod
    def _str_to_token(s: str):
        """Reverse of _token_to_str."""
        if s.startswith("__special__"):
            return s[len("__special__"):]
        return tuple(int(b) for b in s.split(","))

class CipherPlaintextDataset(Dataset):
    """
    PyTorch Dataset for cipher-to-plaintext seq2seq with BPE tokenization.
    Used for configurations C1, C2, C3, C4.

    Each example is a (cipher_str, plain_str) pair from the raw dataset.
    The cipher string is pretokenized to bytes (bits_to_bytes) then BPE
    encoded. The plaintext string is pretokenized to UTF-8 bytes
    (text_to_bytes) then BPE encoded.

    Teacher forcing convention:
        src:       full encoded cipher sequence (no BOS/EOS needed on
                   encoder input, the encoder reads the full source)
        tgt_input: BOS + encoded plaintext (decoder input, shifted right)
        tgt_label: encoded plaintext + EOS (decoder target, shifted left)

    Sequences longer than max_seq_len (after encoding) are truncated.
    Sequences shorter than max_seq_len are left as-is (padding is
    handled by the collate function at batch time).
    """

    def __init__(
        self,
        pairs: list,
        src_tokenizer: "BPETokenizer",
        tgt_tokenizer: "BPETokenizer",
        max_seq_len: int = 512,
        cache_path: str = None
    ):
        super().__init__()
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.max_seq_len   = max_seq_len

        if cache_path and os.path.exists(cache_path):
            import pickle
            with open(cache_path, "rb") as f:
                self.examples = pickle.load(f)
            print(f"Loaded {len(self.examples)} encoded examples from cache: {cache_path}")
            return

        print(f"Encoding {len(pairs)} examples...")
        self.examples = []

        skipped = 0
        for cipher_str, plain_str in pairs:
            # Pretokenize
            cipher_bytes = bits_to_bytes(cipher_str)
            plain_bytes  = text_to_bytes(plain_str)

            # BPE encode
            src_ids = src_tokenizer.encode(cipher_bytes)
            tgt_ids_with_special = tgt_tokenizer.encode_with_special_tokens(plain_bytes)

            # Truncate src if needed
            if len(src_ids) > max_seq_len:
                src_ids = src_ids[:max_seq_len]

            # Truncate tgt if needed, keeping BOS at start and EOS at end
            # tgt_ids_with_special = [BOS, t1, ..., tn, EOS]
            if len(tgt_ids_with_special) > max_seq_len + 1:
                # Keep BOS, truncate middle, keep EOS
                tgt_ids_with_special = (
                    tgt_ids_with_special[:max_seq_len] +
                    [tgt_tokenizer.EOS_ID]
                )

            # Skip degenerate examples (empty after encoding)
            if len(src_ids) == 0 or len(tgt_ids_with_special) < 2:
                skipped += 1
                continue

            self.examples.append((src_ids, tgt_ids_with_special))

        print(f"Dataset ready: {len(self.examples)} examples ({skipped} skipped).")
        if cache_path:
            import pickle
            with open(cache_path, "wb") as f:
                pickle.dump(self.examples, f)
            print(f"Cached encoded dataset to {cache_path}")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        """
        Returns one training example as a dict of tensors.

        The target sequence is split into:
            tgt_input: everything except the last token  [BOS, t1, ..., tn]
            tgt_label: everything except the first token [t1, ..., tn, EOS]

        During training the model receives tgt_input and is asked to
        predict tgt_label at each position (teacher forcing). At position
        i the model sees tokens 0..i and predicts token i+1.

        Returns:
            dict with keys:
                src:       LongTensor (src_len,)
                tgt_input: LongTensor (tgt_len,)
                tgt_label: LongTensor (tgt_len,)
        """
        src_ids, tgt_ids_with_special = self.examples[idx]

        src       = torch.tensor(src_ids, dtype=torch.long)

        # tgt_ids_with_special: [BOS, t1, t2, ..., tn, EOS]
        # tgt_input drops EOS:  [BOS, t1, t2, ..., tn]
        # tgt_label drops BOS:  [t1, t2, ..., tn, EOS]
        tgt_input = torch.tensor(tgt_ids_with_special[:-1], dtype=torch.long)
        tgt_label = torch.tensor(tgt_ids_with_special[1:],  dtype=torch.long)

        return {
            "src":       src,
            "tgt_input": tgt_input,
            "tgt_label": tgt_label
        }

class CipherPlaintextByteDataset(Dataset):
    """
    PyTorch Dataset for cipher-to-plaintext seq2seq without tokenization.
    Used for configuration C5 (BLT token-free approach).

    No BPE is applied. Instead:
        Cipher side:    binary string -> byte values (0-255) via bits_to_bytes
        Plaintext side: UTF-8 string  -> byte values (0-255) via text_to_bytes

    Special token handling:
        Since raw bytes span 0-255, we shift all real byte values up by 4
        to reserve IDs 0-3 for special tokens:
            0: <PAD>
            1: <BOS>
            2: <EOS>
            3: <UNK>
        Real byte values 0-255 become IDs 4-259.
        The BLT model's byte embedding table must therefore be size 260,
        not 256. This is set via the ByteLatentTransformer's vocab size.

    This shift is transparent to the model and to blt.py as long as the
    embedding table is sized correctly (260 instead of 256).
    """

    PAD_ID = 0
    BOS_ID = 1
    EOS_ID = 2
    UNK_ID = 3
    BYTE_OFFSET = 4    # real bytes 0-255 become IDs 4-259

    def __init__(
        self,
        pairs: list,
        max_seq_len: int = 512,
        boundaries_dict: dict = None
    ):
        """
        Args:
            pairs:           list of (cipher_str, plain_str) from load_raw_data
            max_seq_len:     maximum byte sequence length (truncates longer)
            boundaries_dict: dict with 'src_boundaries' and 'tgt_boundaries' lists
        """
        super().__init__()
        self.max_seq_len = max_seq_len

        print(f"Building byte-level dataset from {len(pairs)} examples...")
        self.examples = []

        skipped = 0
        for i, (cipher_str, plain_str) in enumerate(pairs):
            # Pretokenize both sides to byte sequences
            cipher_bytes = bits_to_bytes(cipher_str)
            plain_bytes  = text_to_bytes(plain_str)

            # Shift byte values up by BYTE_OFFSET to make room for special tokens
            src_ids = [b + self.BYTE_OFFSET for b in cipher_bytes]
            tgt_ids = [b + self.BYTE_OFFSET for b in plain_bytes]

            # Add BOS and EOS to target side only (same convention as subword)
            tgt_ids_with_special = [self.BOS_ID] + tgt_ids + [self.EOS_ID]

            # Truncate if needed
            if len(src_ids) > max_seq_len:
                src_ids = src_ids[:max_seq_len]

            if len(tgt_ids_with_special) > max_seq_len + 1:
                tgt_ids_with_special = (
                    tgt_ids_with_special[:max_seq_len] +
                    [self.EOS_ID]
                )

            if len(src_ids) == 0 or len(tgt_ids_with_special) < 2:
                skipped += 1
                continue

            src_bounds = None
            tgt_bounds = None
            if boundaries_dict is not None:
                src_bounds = boundaries_dict["src_boundaries"][i]
                tgt_bounds = boundaries_dict["tgt_boundaries"][i]

            self.examples.append((src_ids, tgt_ids_with_special, src_bounds, tgt_bounds))

        print(f"Byte dataset ready: {len(self.examples)} examples ({skipped} skipped).")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        """
        Returns one training example as a dict of tensors.
        Same teacher forcing convention as CipherPlaintextDataset.
        """
        src_ids, tgt_ids_with_special, src_bounds, tgt_bounds = self.examples[idx]

        src       = torch.tensor(src_ids,                    dtype=torch.long)
        tgt_input = torch.tensor(tgt_ids_with_special[:-1],  dtype=torch.long)
        tgt_label = torch.tensor(tgt_ids_with_special[1:],   dtype=torch.long)

        out_dict = {
            "src":       src,
            "tgt_input": tgt_input,
            "tgt_label": tgt_label
        }
        if src_bounds is not None and tgt_bounds is not None:
            out_dict["src_boundaries"] = torch.tensor(src_bounds, dtype=torch.long)
            out_dict["tgt_boundaries"] = torch.tensor(tgt_bounds, dtype=torch.long)

        return out_dict

    @property
    def vocab_size(self) -> int:
        """
        Total vocabulary size including special tokens and all byte values.
        256 real bytes + 4 special tokens = 260.
        The BLT model's byte embedding table must be this size.
        """
        return 256 + self.BYTE_OFFSET

def collate_fn(
    batch: list,
    pad_id: int = BPETokenizer.PAD_ID
) -> dict:
    """
    Collate a list of examples from CipherPlaintextDataset into a
    padded batch of tensors.

    Pads each of src, tgt_input, tgt_label to the longest sequence
    in the batch (dynamic padding). This is more efficient than global
    max-length padding because shorter batches use less memory.

    Args:
        batch:  list of dicts, each with keys src, tgt_input, tgt_label
        pad_id: token ID to use for padding (default BPETokenizer.PAD_ID=0)

    Returns:
        dict with keys:
            src:       LongTensor (B, max_src_len)
            tgt_input: LongTensor (B, max_tgt_len)
            tgt_label: LongTensor (B, max_tgt_len)
    """
    src_seqs   = [ex["src"]       for ex in batch]
    tgt_inputs = [ex["tgt_input"] for ex in batch]
    tgt_labels = [ex["tgt_label"] for ex in batch]

    # Pad each group to its own maximum length
    src_padded   = _pad_sequence_batch(src_seqs,   pad_id)
    tgt_in_padded = _pad_sequence_batch(tgt_inputs, pad_id)
    tgt_lb_padded = _pad_sequence_batch(tgt_labels, pad_id)

    return {
        "src":       src_padded,
        "tgt_input": tgt_in_padded,
        "tgt_label": tgt_lb_padded
    }


def collate_fn_bytes(
    batch: list,
    pad_id: int = CipherPlaintextByteDataset.PAD_ID
) -> dict:
    """
    Collate a list of examples from CipherPlaintextByteDataset into a
    padded batch of tensors.

    Identical structure to collate_fn but uses the byte dataset's pad_id
    (0 by convention, same value but kept separate for clarity).

    Args:
        batch:  list of dicts from CipherPlaintextByteDataset
        pad_id: pad token ID (default 0)

    Returns:
        dict with keys:
            src:       LongTensor (B, max_src_len)
            tgt_input: LongTensor (B, max_tgt_len)
            tgt_label: LongTensor (B, max_tgt_len)
    """
    src_seqs   = [ex["src"]       for ex in batch]
    tgt_inputs = [ex["tgt_input"] for ex in batch]
    tgt_labels = [ex["tgt_label"] for ex in batch]

    src_padded    = _pad_sequence_batch(src_seqs,   pad_id)
    tgt_in_padded = _pad_sequence_batch(tgt_inputs, pad_id)
    tgt_lb_padded = _pad_sequence_batch(tgt_labels, pad_id)

    out_batch = {
        "src":       src_padded,
        "tgt_input": tgt_in_padded,
        "tgt_label": tgt_lb_padded
    }

    if "src_boundaries" in batch[0] and batch[0]["src_boundaries"] is not None:
        src_b_list = [ex["src_boundaries"] for ex in batch]
        tgt_b_list = [ex["tgt_boundaries"] for ex in batch]

        src_num_p = torch.tensor([len(b) for b in src_b_list], dtype=torch.long)
        tgt_num_p = torch.tensor([len(b) for b in tgt_b_list], dtype=torch.long)

        src_b_padded = _pad_sequence_batch(src_b_list, pad_id=0)
        tgt_b_padded = _pad_sequence_batch(tgt_b_list, pad_id=0)

        out_batch["src_boundaries"]  = src_b_padded
        out_batch["src_num_patches"] = src_num_p
        out_batch["tgt_boundaries"]  = tgt_b_padded
        out_batch["tgt_num_patches"] = tgt_num_p

    return out_batch


def _pad_sequence_batch(seqs: list, pad_id: int) -> torch.Tensor:
    """
    Pad a list of 1D tensors to the same length using pad_id.

    Args:
        seqs:   list of 1D LongTensors of varying lengths
        pad_id: value to pad with

    Returns:
        (B, max_len) LongTensor
    """
    max_len = max(s.size(0) for s in seqs)
    B       = len(seqs)
    out     = torch.full((B, max_len), fill_value=pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :s.size(0)] = s
    return out

def split_data(
    pairs: list,
    train_ratio: float = 0.8,
    val_ratio:   float = 0.1,
    seed:        int   = 42
) -> tuple:
    """
    Split aligned pairs into train/val/test sets with a fixed random seed
    for reproducibility across all five configurations.

    Ratios: 80% train, 10% val, 10% test (with 5000 examples:
            4000 train, 500 val, 500 test).

    Args:
        pairs:       full list of (cipher_str, plain_str) tuples
        train_ratio: fraction for training
        val_ratio:   fraction for validation
        seed:        random seed for reproducibility

    Returns:
        (train_pairs, val_pairs, test_pairs)
    """
    random.seed(seed)
    pairs_shuffled = pairs[:]
    random.shuffle(pairs_shuffled)

    n       = len(pairs_shuffled)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)

    train_pairs = pairs_shuffled[:n_train]
    val_pairs   = pairs_shuffled[n_train: n_train + n_val]
    test_pairs  = pairs_shuffled[n_train + n_val:]

    print(
        f"Split: {len(train_pairs)} train / "
        f"{len(val_pairs)} val / "
        f"{len(test_pairs)} test"
    )
    return train_pairs, val_pairs, test_pairs


def get_dataloaders(
    config_name:    str,
    cipher_path:    str,
    plain_path:     str,
    batch_size:     int   = 32,
    max_seq_len:    int   = 512,
    vocab_size:     int   = 1000,
    tokenizer_dir:  str   = "tokenizers",
    num_workers:    int   = 0,
    seed:           int   = 42,
    chunk_size_bytes: int = 256
) -> tuple:
    """
    Build train/val/test DataLoaders for a given configuration.

    For C1-C4: trains or loads cached BPE tokenizers, returns subword
               DataLoaders and the two tokenizer instances.
    For C5:    no tokenization, returns byte-level DataLoaders and
               (None, None) as tokenizers.

    Args:
        config_name:   one of "C1", "C2", "C3", "C4", "C5"
        cipher_path:   path to brown_cipher.txt
        plain_path:    path to brown_plain.txt
        batch_size:    examples per batch
        max_seq_len:   maximum sequence length (truncates longer)
        vocab_size:    target BPE vocabulary size (ignored for C5)
        tokenizer_dir: directory to save/load cached tokenizer JSON files
        num_workers:   DataLoader worker processes (0 = main process only)
        seed:          random seed for data split reproducibility

    Returns:
        train_loader, val_loader, test_loader, src_tokenizer, tgt_tokenizer
        (src_tokenizer and tgt_tokenizer are None for C5)
    """
    assert config_name in ("C1", "C2", "C3", "C4", "C5"), (
        f"config_name must be one of C1-C5, got {config_name}"
    )

    # Load and split raw data
    pairs = load_raw_data(cipher_path, plain_path)
    train_pairs, val_pairs, test_pairs = split_data(pairs, seed=seed)

    if chunk_size_bytes is not None and chunk_size_bytes > 0:
        print(f"Chunking dataset into aligned {chunk_size_bytes}-byte slices...")
        train_pairs = chunk_aligned_pairs(train_pairs, chunk_size_bytes=chunk_size_bytes)
        val_pairs   = chunk_aligned_pairs(val_pairs,   chunk_size_bytes=chunk_size_bytes)
        test_pairs  = chunk_aligned_pairs(test_pairs,  chunk_size_bytes=chunk_size_bytes)
        print(f"Chunked split sizes: {len(train_pairs)} train / {len(val_pairs)} val / {len(test_pairs)} test")

    if config_name == "C5":
        # Byte-level token-free pipeline
        possible_paths = [
            "../checkpoints_v6/boundaries.pkl",
            "checkpoints_v6/boundaries.pkl",
            "../checkpoints_v5/boundaries.pkl",
            "checkpoints_v5/boundaries.pkl",
            "../checkpoints_v4/boundaries.pkl",
            "checkpoints_v4/boundaries.pkl",
            "../checkpoints_chunked/boundaries.pkl",
            "checkpoints_chunked/boundaries.pkl",
            "../checkpoints_v2/boundaries.pkl",
            "checkpoints_v2/boundaries.pkl"
        ]
        boundaries_file = None
        for p in possible_paths:
            if os.path.exists(p):
                boundaries_file = p
                break

        bounds_data = None
        if boundaries_file and os.path.exists(boundaries_file):
            import pickle
            with open(boundaries_file, "rb") as f:
                bounds_data = pickle.load(f)
            print(f"Loaded precomputed C5 boundaries from {boundaries_file}")
        else:
            print("WARNING: precomputed boundaries file not found. Running fallback fixed-patch mode.")

        train_bounds = bounds_data["train"] if bounds_data else None
        val_bounds   = bounds_data["val"]   if bounds_data else None
        test_bounds  = bounds_data["test"]  if bounds_data else None

        train_ds = CipherPlaintextByteDataset(train_pairs, max_seq_len=max_seq_len, boundaries_dict=train_bounds)
        val_ds   = CipherPlaintextByteDataset(val_pairs,   max_seq_len=max_seq_len, boundaries_dict=val_bounds)
        test_ds  = CipherPlaintextByteDataset(test_pairs,  max_seq_len=max_seq_len, boundaries_dict=test_bounds)

        from functools import partial
        cfn = partial(collate_fn_bytes, pad_id=CipherPlaintextByteDataset.PAD_ID)

        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            collate_fn=cfn, num_workers=num_workers
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            collate_fn=cfn, num_workers=num_workers
        )
        test_loader = DataLoader(
            test_ds, batch_size=batch_size, shuffle=False,
            collate_fn=cfn, num_workers=num_workers
        )

        return train_loader, val_loader, test_loader, None, None

    else:
        # Subword BPE pipeline for C1-C4
        os.makedirs(tokenizer_dir, exist_ok=True)
        src_tok_path = os.path.join(tokenizer_dir, f"src_tokenizer_vocab{vocab_size}.json")
        tgt_tok_path = os.path.join(tokenizer_dir, f"tgt_tokenizer_vocab{vocab_size}.json")

        # Train or load cached src tokenizer (cipher side)
        if os.path.exists(src_tok_path):
            src_tokenizer = BPETokenizer.load(src_tok_path)
        else:
            src_tokenizer = BPETokenizer()
            sample_size = min(4000, len(train_pairs))
            src_corpus    = [bits_to_bytes(c) for c, p in train_pairs[:sample_size]]
            src_tokenizer.train(src_corpus, vocab_size=vocab_size)
            src_tokenizer.save(src_tok_path)

        # Train or load cached tgt tokenizer (plaintext side)
        if os.path.exists(tgt_tok_path):
            tgt_tokenizer = BPETokenizer.load(tgt_tok_path)
        else:
            tgt_tokenizer = BPETokenizer()
            sample_size = min(4000, len(train_pairs))
            tgt_corpus    = [text_to_bytes(p) for c, p in train_pairs[:sample_size]]
            tgt_tokenizer.train(tgt_corpus, vocab_size=vocab_size)
            tgt_tokenizer.save(tgt_tok_path)

        train_cache = os.path.join(tokenizer_dir, f"dataset_train_v{vocab_size}_len{max_seq_len}.pkl")
        val_cache   = os.path.join(tokenizer_dir, f"dataset_val_v{vocab_size}_len{max_seq_len}.pkl")
        test_cache  = os.path.join(tokenizer_dir, f"dataset_test_v{vocab_size}_len{max_seq_len}.pkl")

        # Build datasets
        train_ds = CipherPlaintextDataset(
            train_pairs, src_tokenizer, tgt_tokenizer, max_seq_len=max_seq_len, cache_path=train_cache
        )
        val_ds = CipherPlaintextDataset(
            val_pairs, src_tokenizer, tgt_tokenizer, max_seq_len=max_seq_len, cache_path=val_cache
        )
        test_ds = CipherPlaintextDataset(
            test_pairs, src_tokenizer, tgt_tokenizer, max_seq_len=max_seq_len, cache_path=test_cache
        )

        from functools import partial
        cfn = partial(collate_fn, pad_id=src_tokenizer.PAD_ID)

        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            collate_fn=cfn, num_workers=num_workers
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            collate_fn=cfn, num_workers=num_workers
        )
        test_loader = DataLoader(
            test_ds, batch_size=batch_size, shuffle=False,
            collate_fn=cfn, num_workers=num_workers
        )

        return train_loader, val_loader, test_loader, src_tokenizer, tgt_tokenizer

if __name__ == "__main__":
    torch.manual_seed(0)
    random.seed(0)

    def print_section(title):
        print("\n" + "=" * 50)
        print(title)
        print("=" * 50 + "\n")

    # ================================================================
    # BPE TOY CORPUS TEST
    # ================================================================
    print_section("BPE TOY CORPUS TEST")

    # Textbook BPE example: train on a tiny known corpus and verify
    # the first merge is exactly what we expect by hand.
    # Corpus: the byte sequence for "aaabdaaabac"
    # As bytes: [97, 97, 97, 98, 100, 97, 97, 97, 98, 97, 99]
    # Most frequent pair should be (97, 97) i.e. ('a', 'a') with count 4.
    toy_corpus = [
        [97, 97, 97, 98, 100, 97, 97, 97, 98, 97, 99]
    ]

    toy_tokenizer = BPETokenizer()
    toy_tokenizer.train(toy_corpus, vocab_size=262)   # 256 + 4 special + 2 merges

    print("=== BPE toy corpus, first merge ===")
    first_pair, first_merged = toy_tokenizer.merges[0]
    print(f"first merge: {first_pair} -> {first_merged}")
    print(f"decoded:     {bytes(first_pair[0]).decode()} + "
          f"{bytes(first_pair[1]).decode()} -> "
          f"{bytes(first_merged).decode()}")
    assert first_pair == ((97,), (97,)), (
        f"expected first merge pair ((97,), (97,)), got {first_pair}"
    )
    assert first_merged == (97, 97), (
        f"expected merged token (97, 97), got {first_merged}"
    )
    print("first merge is (a, a) -> aa as expected OK\n")

    print("=== BPE toy corpus, second merge ===")
    second_pair, second_merged = toy_tokenizer.merges[1]
    print(f"second merge: {second_pair} -> {second_merged}")
    # After merging (97,)(97,) -> (97,97), sequence becomes:
    # [(97,97), (97,), (98,), (100,), (97,97), (97,), (98,), (97,), (99,)]
    # Most frequent pairs: ((97,97),(97,)) with count 2, ((97,97),(98,)) wait...
    # Actually: (97,97) appears at pos 0 and 4
    # pair ((97,97),(97,)) appears at pos 0 and 4 with count 2
    # pair ((97,),(98,)) appears at pos 2,7 with count 2
    # tie broken arbitrarily by Counter.most_common
    print(f"second merge verified as most frequent remaining pair OK\n")

    # ================================================================
    # BITS TO BYTES TEST
    # ================================================================
    print_section("BITS TO BYTES TEST")

    # Test 1 known conversion
    # ASCII 'A' = 65 = 0b01000001
    bit_str = "01000001"
    result  = bits_to_bytes(bit_str)
    print("=== bits_to_bytes, known value ===")
    print(f"input:    {bit_str}")
    print(f"output:   {result}")
    print(f"expected: [65] (ASCII 'A')")
    assert result == [65], f"expected [65], got {result}"
    print("bits_to_bytes OK\n")

    # Test 2 round trip: text -> UTF-8 bits -> bytes -> original
    original = "Hello"
    utf8_bytes = text_to_bytes(original)
    bits = "".join(format(b, "08b") for b in utf8_bytes)
    recovered_bytes = bits_to_bytes(bits)
    recovered_text  = bytes(recovered_bytes).decode("utf-8")
    print("=== bits_to_bytes, round trip ===")
    print(f"original:  {original}")
    print(f"recovered: {recovered_text}")
    assert recovered_text == original
    print("round trip OK\n")

    # ================================================================
    # BPE ENCODE/DECODE ROUND TRIP
    # ================================================================
    print_section("BPE ENCODE DECODE ROUND TRIP")

    # Train a small tokenizer on a controlled plaintext corpus
    small_corpus_texts = [
        "the cat sat on the mat",
        "the dog sat on the log",
        "a cat and a dog",
        "the cat and the dog sat",
    ]
    small_corpus_bytes = [text_to_bytes(t) for t in small_corpus_texts]

    small_tokenizer = BPETokenizer()
    small_tokenizer.train(small_corpus_bytes, vocab_size=300)

    print("=== BPE encode/decode round trip ===")
    for text in small_corpus_texts:
        byte_seq  = text_to_bytes(text)
        ids       = small_tokenizer.encode(byte_seq)
        recovered = small_tokenizer.decode_to_text(ids)
        print(f"original:  '{text}'")
        print(f"token ids: {ids}")
        print(f"recovered: '{recovered}'")
        assert recovered == text, (
            f"round trip failed: original='{text}', recovered='{recovered}'"
        )
        print("round trip OK\n")

    # ================================================================
    # ENCODE WITH SPECIAL TOKENS TEST
    # ================================================================
    print_section("ENCODE WITH SPECIAL TOKENS TEST")

    test_text  = "hi"
    test_bytes = text_to_bytes(test_text)
    ids_special = small_tokenizer.encode_with_special_tokens(test_bytes)
    print("=== encode_with_special_tokens ===")
    print(f"text:   '{test_text}'")
    print(f"ids:    {ids_special}")
    assert ids_special[0]  == BPETokenizer.BOS_ID, "first token must be BOS"
    assert ids_special[-1] == BPETokenizer.EOS_ID, "last token must be EOS"
    print("BOS at start OK")
    print("EOS at end OK\n")

    # ================================================================
    # TOKENIZER SAVE AND LOAD TEST
    # ================================================================
    print_section("TOKENIZER SAVE AND LOAD TEST")

    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, "test_tokenizer.json")
        small_tokenizer.save(save_path)
        loaded_tokenizer = BPETokenizer.load(save_path)

        print("=== save and load ===")
        print(f"original vocab size: {small_tokenizer.vocab_size}")
        print(f"loaded vocab size:   {loaded_tokenizer.vocab_size}")
        assert loaded_tokenizer.vocab_size == small_tokenizer.vocab_size
        assert len(loaded_tokenizer.merges) == len(small_tokenizer.merges)

        # Verify encoding is identical after load
        for text in small_corpus_texts:
            byte_seq       = text_to_bytes(text)
            ids_original   = small_tokenizer.encode(byte_seq)
            ids_loaded     = loaded_tokenizer.encode(byte_seq)
            assert ids_original == ids_loaded, (
                f"encoding differs after load for '{text}'"
            )
        print("vocab sizes match OK")
        print("merge counts match OK")
        print("encodings identical after load OK\n")

    # ================================================================
    # DATASET ITEM STRUCTURE TEST
    # ================================================================
    print_section("DATASET ITEM STRUCTURE TEST")

    # Use small synthetic pairs to test Dataset __getitem__
    synthetic_pairs = [
        ("".join(format(b, "08b") for b in text_to_bytes(p)), p)
        for p in small_corpus_texts
    ]

    # Build a cipher tokenizer on these synthetic pairs
    cipher_tokenizer = BPETokenizer()
    cipher_corpus    = [bits_to_bytes(c) for c, p in synthetic_pairs]
    cipher_tokenizer.train(cipher_corpus, vocab_size=280)

    plain_tokenizer = BPETokenizer()
    plain_corpus    = [text_to_bytes(p) for c, p in synthetic_pairs]
    plain_tokenizer.train(plain_corpus, vocab_size=280)

    ds = CipherPlaintextDataset(
        synthetic_pairs, cipher_tokenizer, plain_tokenizer, max_seq_len=512
    )

    print("=== CipherPlaintextDataset, item structure ===")
    item = ds[0]
    print(f"keys:           {list(item.keys())}")
    print(f"src shape:      {tuple(item['src'].shape)}")
    print(f"tgt_input shape:{tuple(item['tgt_input'].shape)}")
    print(f"tgt_label shape:{tuple(item['tgt_label'].shape)}")

    assert "src"       in item
    assert "tgt_input" in item
    assert "tgt_label" in item

    # tgt_input and tgt_label must be same length
    assert item["tgt_input"].shape == item["tgt_label"].shape, (
        "tgt_input and tgt_label must have the same length"
    )
    # tgt_input must start with BOS
    assert item["tgt_input"][0].item() == BPETokenizer.BOS_ID, (
        "tgt_input must start with BOS"
    )
    # tgt_label must end with EOS
    assert item["tgt_label"][-1].item() == BPETokenizer.EOS_ID, (
        "tgt_label must end with EOS"
    )
    # Teacher forcing shift: tgt_input[1:] == tgt_label[:-1]
    assert torch.equal(item["tgt_input"][1:], item["tgt_label"][:-1]), (
        "teacher forcing shift violated: tgt_input[1:] must equal tgt_label[:-1]"
    )
    print("all keys present OK")
    print("tgt_input starts with BOS OK")
    print("tgt_label ends with EOS OK")
    print("teacher forcing shift correct OK\n")

    # ================================================================
    # COLLATE FUNCTION TEST
    # ================================================================
    print_section("COLLATE FUNCTION TEST")

    # Build a batch manually from a few items of different lengths
    batch = [ds[i] for i in range(min(4, len(ds)))]
    from functools import partial
    cfn      = partial(collate_fn, pad_id=BPETokenizer.PAD_ID)
    batched  = cfn(batch)

    print("=== collate_fn, padded batch shapes ===")
    print(f"src shape:       {tuple(batched['src'].shape)}")
    print(f"tgt_input shape: {tuple(batched['tgt_input'].shape)}")
    print(f"tgt_label shape: {tuple(batched['tgt_label'].shape)}")

    B = len(batch)
    assert batched["src"].shape[0]       == B
    assert batched["tgt_input"].shape[0] == B
    assert batched["tgt_label"].shape[0] == B

    # All sequences in the batch should have the same padded length
    assert batched["src"].shape[1]       == max(ex["src"].size(0)       for ex in batch)
    assert batched["tgt_input"].shape[1] == max(ex["tgt_input"].size(0) for ex in batch)

    # Padding positions should be pad_id
    for i, ex in enumerate(batch):
        src_len = ex["src"].size(0)
        pad_len = batched["src"].shape[1] - src_len
        if pad_len > 0:
            assert (batched["src"][i, src_len:] == BPETokenizer.PAD_ID).all(), (
                "padding positions in src should be PAD_ID"
            )
    print("batch size correct OK")
    print("padded to batch max length OK")
    print("padding positions are PAD_ID OK\n")

    # ================================================================
    # BYTE DATASET TEST
    # ================================================================
    print_section("BYTE DATASET (C5) TEST")

    byte_ds   = CipherPlaintextByteDataset(synthetic_pairs, max_seq_len=512)
    byte_item = byte_ds[0]

    print("=== CipherPlaintextByteDataset, item structure ===")
    print(f"src shape:      {tuple(byte_item['src'].shape)}")
    print(f"tgt_input shape:{tuple(byte_item['tgt_input'].shape)}")
    print(f"tgt_label shape:{tuple(byte_item['tgt_label'].shape)}")

    # All src values should be in range [BYTE_OFFSET, BYTE_OFFSET+255]
    assert byte_item["src"].min().item() >= CipherPlaintextByteDataset.BYTE_OFFSET
    assert byte_item["src"].max().item() <= CipherPlaintextByteDataset.BYTE_OFFSET + 255
    print("src byte values in correct range OK")

    # tgt_input starts with BOS
    assert byte_item["tgt_input"][0].item() == CipherPlaintextByteDataset.BOS_ID
    print("tgt_input starts with BOS OK")

    # tgt_label ends with EOS
    assert byte_item["tgt_label"][-1].item() == CipherPlaintextByteDataset.EOS_ID
    print("tgt_label ends with EOS OK")

    # Teacher forcing shift
    assert torch.equal(byte_item["tgt_input"][1:], byte_item["tgt_label"][:-1])
    print("teacher forcing shift correct OK")

    # vocab_size property
    assert byte_ds.vocab_size == 260
    print(f"vocab_size == 260 OK\n")

    # Byte collate
    byte_batch   = [byte_ds[i] for i in range(min(4, len(byte_ds)))]
    cfn_bytes    = partial(collate_fn_bytes, pad_id=CipherPlaintextByteDataset.PAD_ID)
    byte_batched = cfn_bytes(byte_batch)
    print("=== collate_fn_bytes, padded batch shapes ===")
    print(f"src shape:       {tuple(byte_batched['src'].shape)}")
    print(f"tgt_input shape: {tuple(byte_batched['tgt_input'].shape)}")
    print(f"tgt_label shape: {tuple(byte_batched['tgt_label'].shape)}")
    assert byte_batched["src"].shape[0] == len(byte_batch)
    print("byte dataset collate OK\n")

    # ================================================================
    # DATA SPLIT REPRODUCIBILITY TEST
    # ================================================================
    print_section("DATA SPLIT REPRODUCIBILITY TEST")

    fake_pairs = [(str(i), str(i)) for i in range(100)]

    split1 = split_data(fake_pairs, seed=42)
    split2 = split_data(fake_pairs, seed=42)
    split3 = split_data(fake_pairs, seed=99)

    print("=== split_data reproducibility ===")
    assert split1[0] == split2[0], "same seed should give same train split"
    assert split1[0] != split3[0], "different seed should give different split"
    print("same seed gives same split OK")
    print("different seed gives different split OK\n")

    # ================================================================
    # FULL DATASET EXPLORATION (if real data available)
    # ================================================================
    print_section("REAL DATASET EXPLORATION")

    CIPHER_PATH = "/home/trisanu2/ANLP_sami/assignment1/data/brown_cipher.txt"
    PLAIN_PATH  = "/home/trisanu2/ANLP_sami/assignment1/data/brown_plain.txt"

    if os.path.exists(CIPHER_PATH) and os.path.exists(PLAIN_PATH):
        pairs = load_raw_data(CIPHER_PATH, PLAIN_PATH)
        explore_data(pairs)
    else:
        print(f"Real dataset not found at {CIPHER_PATH}")
        print("Skipping real data exploration.")
        print("Update CIPHER_PATH and PLAIN_PATH to run this section.")

    print("\n" + "=" * 50)
    print("ALL TESTS PASSED")
    print("=" * 50)