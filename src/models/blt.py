import torch
import torch.nn as nn
import torch.nn.functional as F
import math

try:
    from .transformer import (
        EncoderDecoderTransformer,
        TransformerConfig,
        EncoderLayer,
        DecoderLayer,
        MultiHeadAttention,
        FeedForward,
        make_src_mask,
        make_tgt_mask,
    )
    from .positional import SinusoidalPositionalEncoding
    from .norm import LayerNorm
except (ImportError, ValueError):
    from transformer import (
        EncoderDecoderTransformer,
        TransformerConfig,
        EncoderLayer,
        DecoderLayer,
        MultiHeadAttention,
        FeedForward,
        make_src_mask,
        make_tgt_mask,
    )
    from positional import SinusoidalPositionalEncoding
    from norm import LayerNorm


def build_segment_mask(
    boundaries: torch.Tensor,
    num_patches: torch.Tensor,
    seq_len: int,
    byte_pad_mask: torch.Tensor = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build binary segment assignment mask and within-patch position indices.

    Args:
        boundaries:    (Batch, max_patches) start index of each patch
        num_patches:   (Batch,) number of valid patches per batch item
        seq_len:       int, total number of bytes in batch (S_bytes)
        byte_pad_mask: (Batch, S_bytes) bool, True for real bytes, False for pad

    Returns:
        segment_mask:     (Batch, max_patches, S_bytes) bool
                          segment_mask[b, k, i] == True if byte i belongs to patch k.
        within_patch_pos: (Batch, S_bytes) long
                          0-indexed position of each byte within its parent patch.
    """
    B, max_p = boundaries.shape
    device = boundaries.device

    # byte_indices: (1, 1, S_bytes)
    byte_idx = torch.arange(seq_len, device=device).view(1, 1, seq_len)

    # starts: (B, max_p, 1)
    starts = boundaries.unsqueeze(-1)

    # ends: (B, max_p, 1) -> start of next patch or actual valid byte length
    ends = torch.full_like(starts, seq_len)
    if byte_pad_mask is not None:
        real_byte_lens = byte_pad_mask.sum(dim=-1).view(B, 1, 1)  # (B, 1, 1)
        ends = torch.min(ends, real_byte_lens)

    # For intermediate patches (k < num_patches - 1), end is the start of the next patch.
    # The last valid patch (k = num_patches - 1) retains real_byte_lens (never zeroed by padding boundaries).
    p_indices = torch.arange(max_p, device=device).view(1, max_p, 1)
    is_intermediate_patch = (p_indices < (num_patches.view(B, 1, 1) - 1)) & (p_indices < (max_p - 1))
    next_boundaries = boundaries.roll(-1, dims=1).unsqueeze(-1)
    ends = torch.where(is_intermediate_patch, next_boundaries, ends)

    # patch_valid_mask: (B, max_p, 1)
    p_indices = torch.arange(max_p, device=device).view(1, max_p, 1)
    p_valid = p_indices < num_patches.view(B, 1, 1)

    # segment_mask: byte_idx >= starts AND byte_idx < ends AND p_valid
    segment_mask = (byte_idx >= starts) & (byte_idx < ends) & p_valid

    if byte_pad_mask is not None:
        segment_mask = segment_mask & byte_pad_mask.unsqueeze(1)

    # Compute within-patch position index for each byte:
    # within_patch_pos = sum_k (byte_idx - start_k) * segment_mask[:, k, :]
    offsets = (byte_idx - starts) * segment_mask.long()  # (B, max_p, S_bytes)
    within_patch_pos = offsets.sum(dim=1)  # (B, S_bytes)

    return segment_mask, within_patch_pos


def make_patch_causal_mask(patch_mask: torch.Tensor) -> torch.Tensor:
    """
    Build a causal mask at patch granularity, combined with patch validity.
    Args:
        patch_mask: (Batch, 1, 1, num_patches) bool
    Returns:
        (Batch, 1, num_patches, num_patches) bool
    """
    num_patches = patch_mask.size(-1)
    device = patch_mask.device
    causal = torch.tril(
        torch.ones(1, 1, num_patches, num_patches, device=device, dtype=torch.bool)
    )
    return patch_mask & causal


class DynamicPatchCrossAttention(nn.Module):
    """
    Converts raw byte sequences into dynamic patch-level representations via
    Cross-Attention Pooling (ACL 2025 BLT standard).

    Query Initialization:
        For each variable-length patch, the query vector is initialized via
        mean-pooling over its constituent byte representations.
    Cross-Attention:
        Patch queries attend over their constituent byte representations
        constrained by a sparse segment attention mask.
    """
    def __init__(
        self,
        d_model: int,
        d_byte: int = 64,
        byte_vocab_size: int = 260,
        num_heads: int = 4,
        dropout: float = 0.1,
        max_seq_len_bytes: int = 2048
    ):
        super().__init__()
        self.d_model = d_model
        self.d_byte = d_byte

        # 1. Byte embedding + projection
        self.byte_embedding = nn.Embedding(byte_vocab_size, d_byte, padding_idx=0)
        self.byte_proj = nn.Linear(d_byte, d_model)
        self.pos_encoding = SinusoidalPositionalEncoding(
            d_model=d_model, max_len=max_seq_len_bytes, dropout=dropout
        )
        self.embed_dropout = nn.Dropout(dropout)

        # 2. Cross-Attention pooling module
        self.cross_attn = MultiHeadAttention(
            d_model=d_model, num_heads=num_heads, dropout=dropout
        )
        self.norm = LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        byte_ids: torch.Tensor,
        boundaries: torch.Tensor,
        num_patches: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            byte_ids:    (Batch, S_bytes) LongTensor
            boundaries:  (Batch, max_patches) LongTensor
            num_patches: (Batch,) LongTensor

        Returns:
            patches:          (Batch, max_patches, d_model)
            patch_mask:       (Batch, 1, 1, max_patches)
            segment_mask:     (Batch, max_patches, S_bytes)
            within_patch_pos: (Batch, S_bytes)
        """
        B, S_bytes = byte_ids.shape
        _, max_p = boundaries.shape

        byte_pad_mask = (byte_ids != 0)  # (B, S_bytes)

        # 1. Byte embeddings with sqrt(d_model) scaling and sinusoidal PE
        b_emb = self.byte_proj(self.byte_embedding(byte_ids)) * math.sqrt(self.d_model)
        H_bytes = self.pos_encoding(b_emb)
        H_bytes = self.embed_dropout(H_bytes)  # (B, S_bytes, d_model)

        # 2. Build segment assignment mask and within-patch positions
        segment_mask, within_patch_pos = build_segment_mask(
            boundaries, num_patches, S_bytes, byte_pad_mask
        )

        # 3. Mean-pool initialization for patch queries:
        # sum_pool: (B, max_p, d_model) = (B, max_p, S_bytes) x (B, S_bytes, d_model)
        seg_float = segment_mask.float()
        sum_pool = torch.bmm(seg_float, H_bytes)
        patch_lengths = seg_float.sum(dim=-1, keepdim=True).clamp(min=1.0)
        Q_init = sum_pool / patch_lengths  # (B, max_p, d_model)

        # 4. Cross-Attention pooling:
        # Queries Q_init attend to H_bytes using segment_mask as attention mask
        # attn_mask: (B, 1, max_p, S_bytes)
        attn_mask = segment_mask.unsqueeze(1)
        pooled, _ = self.cross_attn(Q_init, H_bytes, H_bytes, mask=attn_mask)
        patches = self.norm(Q_init + self.dropout(pooled))

        # 5. Patch validity mask: (B, 1, 1, max_p)
        p_idx = torch.arange(max_p, device=boundaries.device).view(1, 1, 1, max_p)
        patch_mask = (p_idx < num_patches.view(B, 1, 1, 1))

        # Zero out padding patch representations
        patches = patches * patch_mask.squeeze(1).squeeze(1).unsqueeze(-1).float()

        return patches, patch_mask, segment_mask, within_patch_pos


class LocalEncoder(nn.Module):
    """
    Refines patch representations via self-attention over the patch sequence.
    """
    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        num_local_layers: int = 2,
        d_ff: int = 512,
        dropout: float = 0.1,
        max_num_patches: int = 4096
    ):
        super().__init__()
        local_config = TransformerConfig(
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_local_layers,
            d_ff=d_ff,
            dropout=dropout,
            max_seq_len=max_num_patches,
            num_kv_heads=num_heads,
            attention_type='MHA',
            positional_encoding_type='sinusoidal',
            norm_class=LayerNorm
        )
        self.pos_encoding = SinusoidalPositionalEncoding(
            d_model=d_model, max_len=max_num_patches, dropout=dropout
        )
        self.dropout = nn.Dropout(dropout)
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
        x = self.pos_encoding(patches)
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x, src_mask=patch_mask)
        return self.final_norm(x)


class GlobalDecoderStack(nn.Module):
    """
    Patch-level global decoder stack for BLT with causal self-attention
    and cross-attention to encoder patches.
    """
    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        num_layers: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
        max_num_patches: int = 4096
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
            attention_type='MHA',
            positional_encoding_type='sinusoidal',
            norm_class=LayerNorm
        )
        self.pos_encoding = SinusoidalPositionalEncoding(
            d_model=d_model, max_len=max_num_patches, dropout=dropout
        )
        self.dropout = nn.Dropout(dropout)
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
        x = self.pos_encoding(tgt_patches)
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(
                x,
                enc_output=enc_patches,
                src_mask=src_patch_mask,
                tgt_mask=tgt_patch_causal_mask
            )
        return self.final_norm(x)


class DynamicLocalDecoder(nn.Module):
    """
    Dynamic Local Decoder for BLT.
    Expands latent patch representations back across variable byte lengths,
    adds within-patch position embeddings, and applies causal local self-attention.
    """
    def __init__(
        self,
        d_model: int,
        max_within_patch: int = 32,
        num_heads: int = 4,
        num_local_layers: int = 2,
        d_ff: int = 512,
        dropout: float = 0.1,
        byte_vocab_size: int = 260,
        max_seq_len_bytes: int = 2048
    ):
        super().__init__()
        self.d_model = d_model
        self.within_patch_embedding = nn.Embedding(max_within_patch, d_model)
        self.pos_encoding = SinusoidalPositionalEncoding(
            d_model=d_model, max_len=max_seq_len_bytes, dropout=dropout
        )
        self.dropout = nn.Dropout(dropout)

        local_config = TransformerConfig(
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_local_layers,
            d_ff=d_ff,
            dropout=dropout,
            max_seq_len=max_seq_len_bytes,
            num_kv_heads=num_heads,
            attention_type='MHA',
            positional_encoding_type='sinusoidal',
            norm_class=LayerNorm
        )
        self.layers = nn.ModuleList([
            EncoderLayer(local_config, rope=None)
            for _ in range(num_local_layers)
        ])
        self.final_norm = LayerNorm(d_model)
        self.output_projection = nn.Linear(d_model, byte_vocab_size)

    def forward(
        self,
        latent_patches: torch.Tensor,
        segment_mask: torch.Tensor,
        within_patch_pos: torch.Tensor,
        byte_pad_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            latent_patches:   (Batch, max_patches, d_model)
            segment_mask:     (Batch, max_patches, S_bytes) bool
            within_patch_pos: (Batch, S_bytes) long
            byte_pad_mask:    (Batch, S_bytes) bool, True for valid bytes

        Returns:
            logits: (Batch, S_bytes, byte_vocab_size)
        """
        B, max_p, d_model = latent_patches.shape
        _, _, S_bytes = segment_mask.shape
        device = latent_patches.device

        # 1. Expand latent patches to byte sequence length:
        # expanded: (B, S_bytes, d_model) = (B, S_bytes, max_p) x (B, max_p, d_model)
        seg_T = segment_mask.transpose(1, 2).float()  # (B, S_bytes, max_p)
        expanded = torch.bmm(seg_T, latent_patches)   # (B, S_bytes, d_model)

        # 2. Add within-patch position embedding
        pos_clamped = within_patch_pos.clamp(0, self.within_patch_embedding.num_embeddings - 1)
        x = expanded + self.within_patch_embedding(pos_clamped)

        # 3. Add global sequence positional encoding + dropout
        x = self.pos_encoding(x)
        x = self.dropout(x)

        # 4. Build causal + padding byte mask:
        # causal_mask: (1, 1, S_bytes, S_bytes)
        causal_mask = torch.tril(
            torch.ones(1, 1, S_bytes, S_bytes, device=device, dtype=torch.bool)
        )
        if byte_pad_mask is not None:
            # pad_mask: (B, 1, 1, S_bytes)
            pad_mask = byte_pad_mask.unsqueeze(1).unsqueeze(2)
            byte_mask = causal_mask & pad_mask
        else:
            byte_mask = causal_mask

        # 5. Local causal self-attention stack
        for layer in self.layers:
            x = layer(x, src_mask=byte_mask)

        x = self.final_norm(x)
        logits = self.output_projection(x)
        return logits


class ByteLatentTransformer(nn.Module):
    """
    Full Simplified Byte Latent Transformer (BLT) with Entropy-Based Dynamic Patching.

    Architecture:
        1. Source Dynamic Cross-Attention Patching -> LocalEncoder -> enc_patches
        2. Target Dynamic Cross-Attention Patching -> Right-shift with patch_start_vector
        3. Global Decoder Stack (Causal cross-attention) -> dec_patches
        4. Dynamic Local Decoder (Dynamic expansion + Causal refinement) -> byte logits
    """
    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
        d_byte: int = 64,
        byte_vocab_size: int = 260,
        max_seq_len_bytes: int = 2048,
        max_num_patches: int = 4096,
        num_local_layers: int = 2
    ):
        super().__init__()
        self.d_model = d_model
        self.max_num_patches = max_num_patches

        # Source Dynamic Patch Embedding
        self.src_patch_embed = DynamicPatchCrossAttention(
            d_model=d_model,
            d_byte=d_byte,
            byte_vocab_size=byte_vocab_size,
            num_heads=4,
            dropout=dropout,
            max_seq_len_bytes=max_seq_len_bytes
        )

        # Target Dynamic Patch Embedding
        self.tgt_patch_embed = DynamicPatchCrossAttention(
            d_model=d_model,
            d_byte=d_byte,
            byte_vocab_size=byte_vocab_size,
            num_heads=4,
            dropout=dropout,
            max_seq_len_bytes=max_seq_len_bytes
        )

        # Local Encoder stack over patch sequence
        self.encoder = LocalEncoder(
            d_model=d_model,
            num_heads=num_heads,
            num_local_layers=num_layers,
            d_ff=d_ff,
            dropout=dropout,
            max_num_patches=max_num_patches
        )

        # Global Patch Decoder Stack
        self.decoder = GlobalDecoderStack(
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            d_ff=d_ff,
            dropout=dropout,
            max_num_patches=max_num_patches
        )

        # Dynamic Local Decoder (reconstructs byte predictions)
        self.local_decoder = DynamicLocalDecoder(
            d_model=d_model,
            max_within_patch=32,
            num_heads=4,
            num_local_layers=num_local_layers,
            d_ff=512,
            dropout=dropout,
            byte_vocab_size=byte_vocab_size,
            max_seq_len_bytes=max_seq_len_bytes
        )

        # Learned start vector for target patch autoregression
        self.patch_start_vector = nn.Parameter(
            torch.randn(1, 1, d_model) * 0.02
        )

    def forward(
        self,
        src_bytes: torch.Tensor,
        tgt_bytes: torch.Tensor,
        src_boundaries: torch.Tensor,
        src_num_patches: torch.Tensor,
        tgt_boundaries: torch.Tensor,
        tgt_num_patches: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            src_bytes:       (Batch, S_src_bytes) LongTensor
            tgt_bytes:       (Batch, S_tgt_bytes) LongTensor (starts with BOS)
            src_boundaries:  (Batch, max_src_patches) LongTensor
            src_num_patches: (Batch,) LongTensor
            tgt_boundaries:  (Batch, max_tgt_patches) LongTensor
            tgt_num_patches: (Batch,) LongTensor

        Returns:
            logits: (Batch, S_tgt_bytes, 260)
        """
        B = src_bytes.shape[0]

        # 1. Source Dynamic Patching & Encoding
        src_patches, src_patch_mask, _, _ = self.src_patch_embed(
            src_bytes, src_boundaries, src_num_patches
        )
        enc_patches = self.encoder(src_patches, patch_mask=src_patch_mask)

        # 2. Target Dynamic Patching
        tgt_patches, tgt_patch_mask, tgt_seg_mask, tgt_within_pos = self.tgt_patch_embed(
            tgt_bytes, tgt_boundaries, tgt_num_patches
        )

        # 3. Autoregressive Shift on Target Patches:
        # Prepend patch_start_vector and shift right by 1 patch
        start_vec = self.patch_start_vector.expand(B, 1, -1)
        shifted_tgt_patches = torch.cat([start_vec, tgt_patches[:, :-1, :]], dim=1)

        # Shifted patch mask
        true_col = torch.ones(B, 1, 1, 1, device=tgt_patches.device, dtype=torch.bool)
        shifted_tgt_patch_mask = torch.cat([true_col, tgt_patch_mask[:, :, :, :-1]], dim=-1)
        tgt_patch_causal_mask = make_patch_causal_mask(shifted_tgt_patch_mask)

        # 4. Global Decoder Stack
        dec_patches = self.decoder(
            tgt_patches=shifted_tgt_patches,
            enc_patches=enc_patches,
            src_patch_mask=src_patch_mask,
            tgt_patch_causal_mask=tgt_patch_causal_mask
        )

        # 5. Dynamic Local Decoder Reconstruction:
        # Reconstructs full byte logits aligned with ground truth target length
        tgt_byte_pad_mask = (tgt_bytes != 0)
        logits = self.local_decoder(
            latent_patches=dec_patches,
            segment_mask=tgt_seg_mask,
            within_patch_pos=tgt_within_pos,
            byte_pad_mask=tgt_byte_pad_mask
        )

        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == '__main__':
    print('Testing Dynamic BLT Architecture...')
    B = 2
    S_src = 32
    S_tgt = 24
    device = torch.device('cpu')

    src_bytes = torch.randint(4, 250, (B, S_src))
    tgt_bytes = torch.randint(4, 250, (B, S_tgt))
    tgt_bytes[:, 0] = 1  # BOS

    # Dummy boundaries (e.g. patches of length ~4)
    src_bounds = torch.tensor([[0, 4, 8, 12, 16, 20, 24, 28], [0, 5, 9, 14, 18, 23, 27, 30]])
    src_num_p = torch.tensor([8, 8])

    tgt_bounds = torch.tensor([[0, 4, 8, 12, 16, 20], [0, 3, 7, 12, 16, 21]])
    tgt_num_p = torch.tensor([6, 6])

    blt = ByteLatentTransformer(
        d_model=256,
        num_heads=8,
        num_layers=4,
        d_ff=1024,
        dropout=0.1,
        d_byte=64,
        byte_vocab_size=260,
        num_local_layers=2
    )

    logits = blt(src_bytes, tgt_bytes, src_bounds, src_num_p, tgt_bounds, tgt_num_p)
    print(f'Output Logits Shape: {logits.shape} (Expected: ({B}, {S_tgt}, 260))')
    assert logits.shape == (B, S_tgt, 260), 'Shape mismatch!'

    # Test backward gradient flow
    loss = logits.sum()
    loss.backward()
    print('Gradient Flow Test: PASSED')
    print(f'Dynamic BLT Parameter Count: {blt.count_parameters():,}')
    print('ALL DYNAMIC BLT TESTS PASSED!')
