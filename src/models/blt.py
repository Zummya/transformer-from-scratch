import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from transformer import (
    EncoderDecoderTransformer,
    TransformerConfig,
    EncoderLayer,
    DecoderLayer,
    FeedForward,
    make_src_mask,
    make_tgt_mask,
)
from positional import SinusoidalPositionalEncoding
from norm import LayerNorm

def make_patch_causal_mask(patch_mask: torch.Tensor) -> torch.Tensor:
    """
    Build a causal mask at patch granularity, combined with the given
    patch validity mask.

    Analogous to make_tgt_mask in transformer.py, but operates on a
    precomputed patch_mask (from PatchEmbedding) rather than deriving
    validity from a pad token id, since patch validity is determined by
    byte content, not a single pad id per patch.

    Args:
        patch_mask: (Batch, 1, 1, num_patches) bool, 1 for real patches

    Returns:
        (Batch, 1, num_patches, num_patches) combined causal + validity mask
    """
    num_patches = patch_mask.size(-1)
    device      = patch_mask.device

    causal = torch.tril(
        torch.ones(1, 1, num_patches, num_patches, device=device)
    ).bool()

    # Broadcasting: (B, 1, 1, P) & (1, 1, P, P) -> (B, 1, P, P)
    return patch_mask & causal
# blt.py
#
# Byte Latent Transformer (BLT) for token-free sequence-to-sequence learning.
# Used for configuration C5 in the ablation study.
#
# Architecture (three components):
#
#   1. Local Encoder (PatchEmbedding + LocalEncoder):
#      Raw bytes -> byte embeddings -> fixed-size patch aggregation
#      -> small transformer stack -> patch representations
#      Input:  (B, S_bytes)        byte IDs, values 0-255
#      Output: (B, num_patches, d_model)
#
#   2. Global Transformer (EncoderDecoderTransformer from transformer.py):
#      Operates entirely on patch representations, identical to C1.
#      Input:  (B, num_patches_src, d_model) and (B, num_patches_tgt, d_model)
#      Output: (B, num_patches_tgt, d_model)
#
#   3. Local Decoder (LocalDecoder):
#      Patch representations -> byte-level predictions
#      Input:  (B, num_patches_tgt, d_model)
#      Output: (B, S_bytes_tgt, 256)  logits over 256 byte values
#
# Token-free property:
#   No learned subword tokenization (BPE) is used. The model operates
#   directly on raw bytes (0-255). Fixed-size patching groups every
#   patch_size consecutive bytes into one patch vector via mean pooling
#   followed by a local transformer refinement.
#
# Fixed-patch simplification:
#   The original BLT paper uses entropy-based dynamic patching.
#   We use fixed-size patches for simplicity. This preserves the
#   token-free property while keeping the implementation tractable.
#   Justified in the report as a standard simplification.
#
# Integration with dataset.py:
#   C5 data pipeline feeds raw byte sequences (not subword token IDs).
#   dataset.py converts binary strings to byte values (0-255) and
#   English text to UTF-8 byte values (0-255) for C5.


class PatchEmbedding(nn.Module):
    """
    Converts raw byte sequences into patch-level representations.
    Groups every patch_size consecutive bytes into one patch vector
    via mean pooling over byte embeddings, then projects to d_model.

    Padding:
        If S_bytes is not divisible by patch_size, the byte sequence
        is right-padded with zeros to the nearest multiple of patch_size.
        A patch_mask is returned to indicate which patches are real.
    """

    def __init__(
        self,
        d_model:    int,
        patch_size: int = 4,
        d_byte:     int = 64,
        byte_vocab_size: int = 256,
        dropout:    float = 0.1
    ):
        """
        Args:
            d_model:    output dimension, must match global transformer d_model
            patch_size: number of bytes per patch
            d_byte:     intermediate byte embedding dimension before pooling.
                        Kept smaller than d_model since individual bytes
                        carry less information than full patch representations.
                        byte_vocab_size: size of the byte embedding table. Use 256 for
                        raw bytes only, or 260 when special tokens
                        (PAD, BOS, EOS, UNK) are included as in
                        CipherPlaintextByteDataset from dataset.py.

            dropout:    applied after the projection
        """
        super().__init__()
        self.patch_size = patch_size
        self.d_byte     = d_byte
        self.d_model    = d_model

        # Byte embedding table, sized to include special tokens if needed.
        # padding_idx=0 matches CipherPlaintextByteDataset.PAD_ID=0.
        self.byte_embedding = nn.Embedding(byte_vocab_size, d_byte, padding_idx=0)


        # Project aggregated byte embeddings to d_model.
        # Input dim is d_byte (after mean pooling, not patch_size * d_byte)
        # because mean pooling averages across the patch dimension.
        self.projection = nn.Linear(d_byte, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (Batch, S_bytes) byte IDs, values 0-255

        Returns:
            patches:    (Batch, num_patches, d_model)
            patch_mask: (Batch, 1, 1, num_patches) binary mask,
                        1 for real patches, 0 for padding patches.
                        Compatible with make_src_mask output shape
                        for use in attention layers.
        """
        B, S = x.shape

        # 1. Pad byte sequence so S is divisible by patch_size
        remainder = S % self.patch_size
        if remainder != 0:
            pad_len = self.patch_size - remainder
            # Pad with zeros (byte value 0, same as padding_idx)
            x = F.pad(x, (0, pad_len), value=0)

        S_padded    = x.shape[1]
        num_patches = S_padded // self.patch_size

        # 2. Embed each byte: (B, S_padded) -> (B, S_padded, d_byte)
        byte_emb = self.byte_embedding(x)

        # 3. Reshape into patches:
        # (B, S_padded, d_byte) -> (B, num_patches, patch_size, d_byte)
        byte_emb = byte_emb.view(B, num_patches, self.patch_size, self.d_byte)

        # 4. Mean pool across the patch dimension (dim=2):
        # (B, num_patches, patch_size, d_byte) -> (B, num_patches, d_byte)
        # Mean pooling aggregates the byte information within each patch.
        # More sophisticated alternatives: max pooling, learned pooling,
        # or using the last byte's embedding. Mean is simplest and stable.
        patch_emb = byte_emb.mean(dim=2)

        # 5. Project to d_model:
        # (B, num_patches, d_byte) -> (B, num_patches, d_model)
        patches = self.dropout(self.projection(patch_emb))

        # 6. Build patch mask.
        # A patch is real if at least one of its bytes was a non-zero byte
        # in the ORIGINAL (pre-pad) sequence.
        # We check the original x (before padding was added).
        # Reshape original bytes into patches and check if any byte is nonzero.
        # orig_bytes shape after padding: (B, num_patches, patch_size)
        orig_bytes  = x.view(B, num_patches, self.patch_size)

        # A patch is real if any byte in it is nonzero: (B, num_patches)
        real_patches = (orig_bytes != 0).any(dim=-1)

        # Reshape to (B, 1, 1, num_patches) to match attention mask convention
        patch_mask = real_patches.unsqueeze(1).unsqueeze(2)

        return patches, patch_mask


class LocalEncoder(nn.Module):
    """
    Small transformer stack that refines patch representations.

    Runs num_local_layers of EncoderLayer (reused from transformer.py)
    over the patch sequence, allowing patches to exchange information
    via self-attention before being passed to the global transformer.

    This compensates for the information loss from mean pooling in
    PatchEmbedding: neighboring patches can now attend to each other
    to recover context that pure pooling would discard.
    """

    def __init__(
        self,
        d_model:         int,
        num_heads:       int = 4,
        num_local_layers: int = 2,
        d_ff:            int = 512,
        dropout:         float = 0.1,
        max_num_patches: int = 512
    ):
        """
        Args:
            d_model:          must match global transformer d_model
            num_heads:        typically fewer than the global transformer
                               since local layers are lightweight
            num_local_layers: depth of the local encoder, kept shallow
                               (1-2 layers) since its job is local
                               refinement, not deep reasoning
            d_ff:              FFN inner dimension for local layers
            dropout:           dropout probability
            max_num_patches:   maximum number of patches expected,
                               used for positional encoding cache size
        """
        super().__init__()

        # Build a lightweight config to reuse EncoderLayer from transformer.py.
        # This avoids duplicating attention/FFN/norm logic that we already
        # implemented and tested in Phase 4.
        local_config = TransformerConfig(
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_local_layers,
            d_ff=d_ff,
            dropout=dropout,
            max_seq_len=max_num_patches,
            num_kv_heads=num_heads,       # standard MHA, no GQA in local layers
            attention_type="MHA",
            positional_encoding_type="sinusoidal",
            norm_class=LayerNorm
        )

        # Sinusoidal PE over the patch sequence (patches are positions now,
        # not bytes).
        self.pos_encoding = SinusoidalPositionalEncoding(
            d_model=d_model,
            max_len=max_num_patches,
            dropout=dropout
        )

        self.layers = nn.ModuleList([
            EncoderLayer(local_config, rope=None)
            for _ in range(num_local_layers)
        ])

        self.final_norm = LayerNorm(d_model)

    def forward(
        self,
        patches: torch.Tensor,
        patch_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            patches:    (Batch, num_patches, d_model) from PatchEmbedding
            patch_mask: (Batch, 1, 1, num_patches) binary mask, optional

        Returns:
            (Batch, num_patches, d_model) refined patch representations
        """
        x = self.pos_encoding(patches)

        for layer in self.layers:
            x = layer(x, src_mask=patch_mask)

        return self.final_norm(x)

class LocalDecoder(nn.Module):
    """
    Expands patch-level representations back to byte-level logits.

    Design decision: uses non-causal (bidirectional) self-attention
    within the expanded byte sequence, not autoregressive causal attention.

    Justification: causality across patches is already enforced by the
    global decoder (each patch representation only depends on previous
    patches due to its causal self-attention). Within a single patch,
    all bytes are revealed together once the patch representation is
    known, so the local decoder's job is refinement and expansion, not
    further autoregressive generation. This mirrors how a patch is
    treated as one atomic unit of information once decoded.

    Alternative (not implemented): a fully causal local decoder that
    generates bytes one at a time even within a patch, closer to the
    original BLT paper. This is more expensive and was judged unnecessary
    for the scope of this assignment; the simplification is justified
    in the report.
    """

    def __init__(
        self,
        d_model:          int,
        patch_size:       int = 4,
        num_heads:        int = 4,
        num_local_layers: int = 2,
        d_ff:             int = 512,
        dropout:          float = 0.1,
        byte_vocab_size:  int = 256,
        max_num_patches:  int = 512
    ):
        """
        Args:
            d_model:          must match global transformer d_model
            patch_size:       number of bytes per patch, must match
                               the PatchEmbedding used on the target side
            num_heads:        attention heads for local layers
            num_local_layers: depth of the local decoder
            d_ff:              FFN inner dimension
            dropout:           dropout probability
            max_num_patches:   maximum number of patches expected
        """
        super().__init__()
        self.patch_size = patch_size
        self.d_model    = d_model

        # Learned embedding indicating a byte's position within its patch.
        # Without this, all patch_size expanded copies of a patch vector
        # would be identical, and the model could not distinguish which
        # byte position it is predicting.
        self.within_patch_embedding = nn.Embedding(patch_size, d_model)

        # Sinusoidal PE over the full expanded byte sequence, gives the
        # model absolute position information across the whole sequence,
        # not just within a patch.
        max_bytes = max_num_patches * patch_size
        self.pos_encoding = SinusoidalPositionalEncoding(
            d_model=d_model,
            max_len=max_bytes,
            dropout=dropout
        )

        # Reuse EncoderLayer for the local refinement stack. Self-attention
        # here is bidirectional (see class docstring for justification).
        local_config = TransformerConfig(
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_local_layers,
            d_ff=d_ff,
            dropout=dropout,
            max_seq_len=max_bytes,
            num_kv_heads=num_heads,
            attention_type="MHA",
            positional_encoding_type="sinusoidal",
            norm_class=LayerNorm
        )

        self.layers = nn.ModuleList([
            EncoderLayer(local_config, rope=None)
            for _ in range(num_local_layers)
        ])

        self.final_norm = LayerNorm(d_model)

        # Final projection to byte vocabulary. Sized to include special
        # tokens if if byte_vocab_size=260, matching PatchEmbedding's table.
        self.output_projection = nn.Linear(d_model, byte_vocab_size)

    def forward(
        self,
        patches: torch.Tensor,
        patch_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            patches:    (Batch, num_patches, d_model) from global transformer
            patch_mask: (Batch, 1, 1, num_patches) binary mask, optional.
                        Will be expanded to byte-level granularity internally.

        Returns:
            logits: (Batch, num_patches * patch_size, 256)
                    unnormalized scores over byte vocabulary
        """
        B, num_patches, _ = patches.shape
        S_bytes = num_patches * self.patch_size

        # 1. Expand each patch vector into patch_size identical copies.
        # (B, num_patches, d_model) -> (B, S_bytes, d_model)
        # repeat_interleave duplicates each patch consecutively:
        # patch [A, B] with patch_size=3 -> [A, A, A, B, B, B]
        expanded = patches.repeat_interleave(self.patch_size, dim=1)

        # 2. Add within-patch position embedding so the patch_size copies
        # of each patch become distinguishable.
        # positions cycle: [0, 1, 2, 0, 1, 2, ...] for patch_size=3
        positions = torch.arange(
            self.patch_size, device=patches.device
        ).repeat(num_patches)                       # (S_bytes,)
        within_patch_emb = self.within_patch_embedding(positions)  # (S_bytes, d_model)
        x = expanded + within_patch_emb.unsqueeze(0)  # broadcast over batch

        # 3. Add absolute sinusoidal positional encoding over the full
        # byte sequence.
        x = self.pos_encoding(x)

        # 4. Expand patch_mask to byte-level granularity if provided.
        # Each patch's mask value applies to all patch_size bytes within it.
        byte_mask = None
        if patch_mask is not None:
            # patch_mask: (B, 1, 1, num_patches) -> (B, 1, 1, S_bytes)
            byte_mask = patch_mask.repeat_interleave(self.patch_size, dim=-1)

        # 5. Run through local refinement layers (bidirectional self-attention).
        for layer in self.layers:
            x = layer(x, src_mask=byte_mask)

        x = self.final_norm(x)

        # 6. Project to byte vocabulary logits.
        logits = self.output_projection(x)

        return logits

class GlobalDecoderStack(nn.Module):
    """
    Patch-level decoder stack for BLT.

    Reuses DecoderLayer from transformer.py to apply causal self-attention
    over target patches and cross-attention to source patch representations
    from the encoder side. This plays the same role as the global decoder
    in the standard C1 to C4 architecture, but operates on patches instead
    of subword tokens.
    """

    def __init__(
        self,
        d_model:         int,
        num_heads:       int = 8,
        num_layers:      int = 4,
        d_ff:            int = 1024,
        dropout:         float = 0.1,
        max_num_patches: int = 512
    ):
        super().__init__()

        local_config = TransformerConfig(
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            d_ff=d_ff,
            dropout=dropout,
            max_seq_len=max_num_patches,
            num_kv_heads=num_heads,
            attention_type="MHA",
            positional_encoding_type="sinusoidal",
            norm_class=LayerNorm
        )

        self.pos_encoding = SinusoidalPositionalEncoding(
            d_model=d_model,
            max_len=max_num_patches,
            dropout=dropout
        )

        self.layers = nn.ModuleList([
            DecoderLayer(local_config, rope=None)
            for _ in range(num_layers)
        ])

        self.final_norm = LayerNorm(d_model)

    def forward(
        self,
        tgt_patches: torch.Tensor,
        enc_patches: torch.Tensor,
        src_patch_mask: torch.Tensor = None,
        tgt_patch_causal_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            tgt_patches:            (Batch, num_patches_tgt, d_model)
            enc_patches:            (Batch, num_patches_src, d_model)
            src_patch_mask:         (Batch, 1, 1, num_patches_src)
            tgt_patch_causal_mask:  (Batch, 1, num_patches_tgt, num_patches_tgt)

        Returns:
            (Batch, num_patches_tgt, d_model)
        """
        x = self.pos_encoding(tgt_patches)

        for layer in self.layers:
            x = layer(
                x,
                enc_output=enc_patches,
                src_mask=src_patch_mask,
                tgt_mask=tgt_patch_causal_mask
            )

        return self.final_norm(x)

class ByteLatentTransformer(nn.Module):
    """
    Full Byte Latent Transformer for token-free sequence-to-sequence tasks.

    Pipeline:
        src_bytes -> PatchEmbedding -> LocalEncoder (acts as encoder stack)
                                            -> enc_patches
        tgt_bytes -> PatchEmbedding -> GlobalDecoderStack(enc_patches)
                                            -> dec_patches
        dec_patches -> LocalDecoder -> byte logits

    Note on naming: LocalEncoder performs full (non-windowed) self-attention
    across all patches, so it plays the role of the "global" encoder in
    this simplified implementation. True BLT distinguishes local
    (windowed) and global (full) attention scopes; we do not implement
    windowed attention, which is documented as a simplification in the
    report.
    """

    def __init__(
        self,
        d_model:           int = 256,
        num_heads:          int = 8,
        num_layers:         int = 4,
        d_ff:               int = 1024,
        dropout:            float = 0.1,
        patch_size:         int = 4,
        d_byte:             int = 64,
        byte_vocab_size:    int = 256,
        max_seq_len_bytes:  int = 2048,
        num_local_layers:   int = 2
    ):
        """
        Args:
            d_model:           shared dimension across local and global stacks
            num_heads:         attention heads for the global stacks
            num_layers:        depth of the global encoder/decoder stacks,
                                kept equal to C1 to C4's num_layers for a
                                fair ablation comparison
            d_ff:               FFN inner dimension for global stacks
            dropout:            dropout probability
            patch_size:         bytes per patch, used for both src and tgt
            d_byte:             byte embedding dimension before pooling
            max_seq_len_bytes:  maximum raw byte sequence length expected
            num_local_layers:   depth of LocalDecoder's refinement stack,
                                kept shallow since its job is expansion,
                                not deep reasoning
        """
        super().__init__()

        max_num_patches = math.ceil(max_seq_len_bytes / patch_size)

        # Separate patch embeddings for source and target, mirroring the
        # separate src/tgt embedding tables in the standard transformer.
        self.src_patch_embed = PatchEmbedding(
            d_model=d_model, patch_size=patch_size, d_byte=d_byte,
            byte_vocab_size=byte_vocab_size, dropout=dropout
        )
        self.tgt_patch_embed = PatchEmbedding(
            d_model=d_model, patch_size=patch_size, d_byte=d_byte,
            byte_vocab_size=byte_vocab_size, dropout=dropout
        )

        # Encoder stack, reused LocalEncoder acting as the full encoder.
        self.encoder = LocalEncoder(
            d_model=d_model,
            num_heads=num_heads,
            num_local_layers=num_layers,
            d_ff=d_ff,
            dropout=dropout,
            max_num_patches=max_num_patches
        )

        # Decoder stack, causal self-attention plus cross-attention to
        # encoder patches.
        self.decoder = GlobalDecoderStack(
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            d_ff=d_ff,
            dropout=dropout,
            max_num_patches=max_num_patches
        )

        # Expands decoder patch output back to byte-level logits.
        self.local_decoder = LocalDecoder(
            d_model=d_model,
            patch_size=patch_size,
            num_heads=num_heads,
            num_local_layers=num_local_layers,
            d_ff=d_ff,
            dropout=dropout,
            byte_vocab_size=byte_vocab_size,
            max_num_patches=max_num_patches
        )

        self._init_weights()

    def _init_weights(self):
        """Same initialization convention as EncoderDecoderTransformer."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        src_bytes: torch.Tensor,
        tgt_bytes: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            src_bytes: (Batch, S_src_bytes) byte IDs, values 0-255
            tgt_bytes: (Batch, S_tgt_bytes) byte IDs, values 0-255

        Returns:
            logits: (Batch, S_tgt_bytes_padded, 256)
                    S_tgt_bytes_padded is S_tgt_bytes rounded up to the
                    nearest multiple of patch_size. Callers should pad
                    target labels to match, or slice logits back down
                    to S_tgt_bytes, whichever is more convenient in
                    the training loop.
        """
        # Encode source
        src_patches, src_patch_mask = self.src_patch_embed(src_bytes)
        enc_patches = self.encoder(src_patches, patch_mask=src_patch_mask)

        # Prepare target
        tgt_patches, tgt_patch_mask = self.tgt_patch_embed(tgt_bytes)
        tgt_causal_mask = make_patch_causal_mask(tgt_patch_mask)

        # Decode
        dec_patches = self.decoder(
            tgt_patches,
            enc_patches,
            src_patch_mask=src_patch_mask,
            tgt_patch_causal_mask=tgt_causal_mask
        )

        # Expand back to bytes
        logits = self.local_decoder(dec_patches, patch_mask=tgt_patch_mask)

        return logits

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
if __name__ == "__main__":
    torch.manual_seed(0)

    def print_section(title):
        print("\n" + "=" * 50)
        print(title)
        print("=" * 50 + "\n")

    B = 2

    # ================================================================
    # PATCH EMBEDDING TESTS
    # ================================================================
    print_section("PATCH EMBEDDING TESTS")

    d_model    = 256
    patch_size = 4
    S_bytes    = 22    # deliberately not divisible by patch_size

    patch_embed = PatchEmbedding(d_model=d_model, patch_size=patch_size, d_byte=64)

    # Test 1 shape and padding check
    src = torch.randint(1, 256, (B, S_bytes))
    patches, patch_mask = patch_embed(src)

    expected_num_patches = math.ceil(S_bytes / patch_size)
    print("=== PatchEmbedding, shapes ===")
    print(f"input bytes:     {tuple(src.shape)}")
    print(f"expected patches: {expected_num_patches}")
    print(f"patches shape:    {tuple(patches.shape)}")
    print(f"patch_mask shape: {tuple(patch_mask.shape)}")
    assert patches.shape == (B, expected_num_patches, d_model)
    assert patch_mask.shape == (B, 1, 1, expected_num_patches)
    print("shapes OK\n")

    # Test 2 padding patch is still marked real if it contains real bytes
    print("=== PatchEmbedding, padding patch validity ===")
    # S_bytes=22, patch_size=4 -> 6 patches, last patch has 2 real bytes + 2 pad
    print(f"patch_mask for batch 0: {patch_mask[0, 0, 0].tolist()}")
    assert patch_mask[0, 0, 0].all(), (
        "last patch contains real bytes so should be marked real"
    )
    print("padding patch correctly marked real (partial content) OK\n")

    # Test 3 all-zero patch is marked as padding
    print("=== PatchEmbedding, all-padding patch detection ===")
    src_with_pad = torch.zeros(B, 8, dtype=torch.long)
    src_with_pad[:, :4] = torch.randint(1, 256, (B, 4))    # first patch real
    # second patch (indices 4-7) stays all zeros -> padding patch

    _, mask_with_pad = patch_embed(src_with_pad)
    print(f"patch_mask: {mask_with_pad[0, 0, 0].tolist()}")
    assert mask_with_pad[0, 0, 0, 0] == True, "first patch should be real"
    assert mask_with_pad[0, 0, 0, 1] == False, "second patch should be padding"
    print("all-padding patch correctly detected OK\n")

    # ================================================================
    # LOCAL ENCODER TESTS
    # ================================================================
    print_section("LOCAL ENCODER TESTS")

    local_enc = LocalEncoder(d_model=d_model, num_heads=4, num_local_layers=2)

    # Test 4 shape preserved
    out = local_enc(patches, patch_mask=patch_mask)
    print("=== LocalEncoder, shapes ===")
    print(f"input:  {tuple(patches.shape)}")
    print(f"output: {tuple(out.shape)}")
    assert out.shape == patches.shape
    print("shapes OK\n")

    # ================================================================
    # LOCAL DECODER TESTS
    # ================================================================
    print_section("LOCAL DECODER TESTS")

    local_dec = LocalDecoder(d_model=d_model, patch_size=patch_size, num_heads=4, num_local_layers=2)

    # Test 5 shape expansion check
    dec_out = local_dec(out, patch_mask=patch_mask)
    expected_bytes = expected_num_patches * patch_size
    print("=== LocalDecoder, shape expansion ===")
    print(f"input patches:  {tuple(out.shape)}")
    print(f"expected bytes: {expected_bytes}")
    print(f"output logits:  {tuple(dec_out.shape)}")
    assert dec_out.shape == (B, expected_bytes, 256)
    print("shape expansion OK\n")

    # Test 6 within-patch embedding differentiates positions
    # Since all copies of a patch start identical (before within-patch emb),
    # the output logits for the patch_size positions within one patch
    # should NOT be identical after the within-patch embedding is added.
    print("=== LocalDecoder, within-patch differentiation ===")
    first_patch_logits = dec_out[0, :patch_size, :]    # (patch_size, 256)
    all_identical = all(
        torch.allclose(first_patch_logits[0], first_patch_logits[i], atol=1e-4)
        for i in range(1, patch_size)
    )
    print(f"all byte positions within first patch identical: {all_identical} (expect False)")
    assert not all_identical, (
        "within-patch positions should be differentiated, got identical logits"
    )
    print("within-patch differentiation OK\n")

    # ================================================================
    # PATCH CAUSAL MASK TESTS
    # ================================================================
    print_section("PATCH CAUSAL MASK TESTS")

    # Test 7 causal structure
    small_patch_mask = torch.ones(1, 1, 1, 5, dtype=torch.bool)
    causal = make_patch_causal_mask(small_patch_mask)
    print("=== make_patch_causal_mask, structure ===")
    print(f"shape: {tuple(causal.shape)}")
    print(causal[0, 0].int())
    assert causal.shape == (1, 1, 5, 5)
    upper_triangle = causal[0, 0].triu(diagonal=1)
    assert upper_triangle.sum() == 0, "upper triangle must be zero"
    print("causal structure OK\n")

    # ================================================================
    # FULL BLT END TO END TEST
    # ================================================================
    print_section("FULL BLT END TO END TEST")

    blt = ByteLatentTransformer(
        d_model=128,
        num_heads=4,
        num_layers=2,
        d_ff=512,
        patch_size=4,
        d_byte=32,
        max_seq_len_bytes=256,
        num_local_layers=2
    )
    blt.eval()

    S_src_bytes = 40
    S_tgt_bytes = 30

    src_bytes = torch.randint(1, 256, (B, S_src_bytes))
    tgt_bytes = torch.randint(1, 256, (B, S_tgt_bytes))

    with torch.no_grad():
        logits = blt(src_bytes, tgt_bytes)

    expected_tgt_bytes_padded = math.ceil(S_tgt_bytes / 4) * 4
    print("=== ByteLatentTransformer, end to end ===")
    print(f"src_bytes shape: {tuple(src_bytes.shape)}")
    print(f"tgt_bytes shape: {tuple(tgt_bytes.shape)}")
    print(f"logits shape:    {tuple(logits.shape)}")
    print(f"expected:        ({B}, {expected_tgt_bytes_padded}, 256)")
    assert logits.shape == (B, expected_tgt_bytes_padded, 256)
    print("end to end shape OK\n")

    print(f"BLT parameter count: {blt.count_parameters():,}")

    # ================================================================
    # GRADIENT FLOW TEST
    # ================================================================
    print_section("GRADIENT FLOW TEST")

    blt.train()
    logits = blt(src_bytes, tgt_bytes)
    loss = logits.sum()
    loss.backward()

    none_grads = [
        name for name, p in blt.named_parameters()
        if p.requires_grad and p.grad is None
    ]
    nan_grads = [
        name for name, p in blt.named_parameters()
        if p.requires_grad and p.grad is not None and torch.isnan(p.grad).any()
    ]

    print("=== Gradient flow check (BLT) ===")
    if none_grads:
        print(f"parameters with None gradients: {none_grads}")
    else:
        print("all parameters received gradients OK")
    assert len(none_grads) == 0, f"None gradients found: {none_grads}"

    if nan_grads:
        print(f"parameters with NaN gradients: {nan_grads}")
    else:
        print("no NaN gradients OK")
    assert len(nan_grads) == 0, f"NaN gradients found: {nan_grads}"

    # ================================================================
    # PARAMETER COMPARISON WITH C1
    # ================================================================
    print_section("PARAMETER COMPARISON: BLT vs C1")

    c1_config = TransformerConfig.C1(
        d_model=128,
        num_heads=4,
        num_layers=2,
        d_ff=512,
        src_vocab_size=512,
        tgt_vocab_size=512,
        max_seq_len=256
    )
    c1_model = EncoderDecoderTransformer(c1_config)

    print(f"{'Model':<20} {'Parameters':>15}")
    print("-" * 40)
    print(f"{'C1 (standard)':<20} {c1_model.count_parameters():>15,}")
    print(f"{'C5 (BLT)':<20} {blt.count_parameters():>15,}")
    diff = blt.count_parameters() - c1_model.count_parameters()
    print(f"\nDifference (BLT - C1): {diff:,} parameters")
    print("(BLT overhead comes from PatchEmbedding and LocalDecoder's local stack)")

    print("\n" + "=" * 50)
    print("ALL TESTS PASSED")
    print("=" * 50)