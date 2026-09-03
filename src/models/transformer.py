import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass, field
from typing import Type

try:
    from .attention import MultiHeadAttention, GroupedQueryAttention
    from .positional import SinusoidalPositionalEncoding, RotaryPositionalEmbedding
    from .norm import LayerNorm, RMSNorm
except (ImportError, ValueError):
    from attention import MultiHeadAttention, GroupedQueryAttention
    from positional import SinusoidalPositionalEncoding, RotaryPositionalEmbedding
    from norm import LayerNorm, RMSNorm

def make_src_mask(src: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
    """
    Create a padding mask for the source sequence.

    Marks real tokens as 1 and padding tokens as 0.
    Used in:
        - Encoder self-attention (prevents attending to padding)
        - Decoder cross-attention (prevents decoder from attending
          to padding positions in the encoder output)

    Args:
        src:     (Batch, SeqLen_src) source token IDs
        pad_idx: token ID used for padding, default 0

    Returns:
        (Batch, 1, 1, SeqLen_src) binary mask
        The (1, 1) dims broadcast over (num_heads, SeqLen_Q) in attention.
    """
    # Compare each token ID to pad_idx.
    # Result is True where token is NOT padding, False where it is.
    # (B, S) -> (B, 1, 1, S)
    return (src != pad_idx).unsqueeze(1).unsqueeze(2)


def make_tgt_mask(tgt: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
    """
    Create a combined causal + padding mask for the target sequence.

    Combines two constraints:
        1. Causal mask: position i cannot attend to positions > i
                        (prevents the decoder from seeing the future)
        2. Padding mask: padding tokens cannot be attended to

    Both constraints must be satisfied for a position to be attended to.

    Used in:
        - Decoder masked self-attention only

    Args:
        tgt:     (Batch, SeqLen_tgt) target token IDs
        pad_idx: token ID used for padding, default 0

    Returns:
        (Batch, 1, SeqLen_tgt, SeqLen_tgt) binary mask
    """
    S = tgt.size(1)

    # Padding mask: (B, 1, 1, S)
    # True where token is NOT padding.
    pad_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)

    # Causal mask: (1, 1, S, S) lower triangular matrix of ones.
    # Position i can attend to positions 0..i (inclusive), not i+1..S-1.
    # torch.tril sets upper triangle to 0, keeping lower triangle as 1.
    causal_mask = torch.tril(torch.ones(1, 1, S, S, device=tgt.device)).bool()

    # Combine: a position is valid only if it is BOTH
    # a real token (pad_mask) AND not in the future (causal_mask).
    # Broadcasting: (B, 1, 1, S) & (1, 1, S, S) -> (B, 1, S, S)
    return pad_mask & causal_mask

@dataclass
class TransformerConfig:
    """
    Single configuration object that fully specifies a transformer variant.
    Changing one field here is all that is needed to switch between C1 to C5.

    Architectural choices per configuration:
        C1: MHA + sinusoidal + LayerNorm + subword tokenization (base)
        C2: MHA + RoPE       + LayerNorm + subword tokenization
        C3: GQA + sinusoidal + LayerNorm + subword tokenization
        C4: MHA + sinusoidal + RMSNorm   + subword tokenization
        C5: MHA + sinusoidal + LayerNorm + BLT token-free
    """

    # Core dimensions
    d_model:         int   = 256
    num_heads:       int   = 8
    num_layers:      int   = 4
    d_ff:            int   = 1024    # inner dim of FFN, typically 4 * d_model
    dropout:         float = 0.1

    # Sequence and vocabulary
    max_seq_len:     int   = 512
    src_vocab_size:  int   = 512     # set properly after BPE training
    tgt_vocab_size:  int   = 512     # set properly after BPE training
    pad_idx:         int   = 0

    # GQA specific: number of key/value heads.
    # For MHA set num_kv_heads == num_heads.
    # For GQA set num_kv_heads < num_heads with num_heads % num_kv_heads == 0.
    num_kv_heads:    int   = 8

    # Ablation study knobs
    # attention_type: "MHA" or "GQA"
    attention_type:           str        = "MHA"
    # positional_encoding_type: "sinusoidal" or "rope"
    positional_encoding_type: str        = "sinusoidal"
    # norm_class: LayerNorm or RMSNorm (pass the class itself, not an instance)
    norm_class:               Type[nn.Module] = field(default=LayerNorm)

    @classmethod
    def C1(cls, **kwargs) -> "TransformerConfig":
        """Base configuration."""
        return cls(
            attention_type="MHA",
            positional_encoding_type="sinusoidal",
            norm_class=LayerNorm,
            num_kv_heads=8,
            **kwargs
        )

    @classmethod
    def C2(cls, **kwargs) -> "TransformerConfig":
        """RoPE positional encoding."""
        return cls(
            attention_type="MHA",
            positional_encoding_type="rope",
            norm_class=LayerNorm,
            num_kv_heads=8,
            **kwargs
        )

    @classmethod
    def C3(cls, **kwargs) -> "TransformerConfig":
        """Grouped Query Attention."""
        return cls(
            attention_type="GQA",
            positional_encoding_type="sinusoidal",
            norm_class=LayerNorm,
            num_kv_heads=4,    # 8 Q heads, 4 KV heads, groups of 2
            **kwargs
        )

    @classmethod
    def C4(cls, **kwargs) -> "TransformerConfig":
        """RMSNorm normalization."""
        return cls(
            attention_type="MHA",
            positional_encoding_type="sinusoidal",
            norm_class=RMSNorm,
            num_kv_heads=8,
            **kwargs
        )

    @classmethod
    def C5(cls, **kwargs) -> "TransformerConfig":
        """BLT token-free tokenization. Architecture identical to C1."""
        return cls(
            attention_type="MHA",
            positional_encoding_type="sinusoidal",
            norm_class=LayerNorm,
            num_kv_heads=8,
            **kwargs
        )
        
class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network from 'Attention Is All You Need'.

    Applied identically and independently to each token position.
    Two linear transformations with a GELU activation in between:
        FFN(x) = GELU(x @ W1 + b1) @ W2 + b2

    Inner dimension d_ff is typically 4 * d_model.
    We use GELU instead of the paper's ReLU following modern practice
    (GPT-2, BERT etc.) for slightly better empirical performance.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()

        self.linear1 = nn.Linear(config.d_model, config.d_ff)
        self.linear2 = nn.Linear(config.d_ff, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (Batch, SeqLen, d_model)

        Returns:
            (Batch, SeqLen, d_model)
        """
        # linear1 expands: (B, S, d_model) -> (B, S, d_ff)
        # linear2 contracts: (B, S, d_ff)   -> (B, S, d_model)
        return self.linear2(self.dropout(F.gelu(self.linear1(x))))

class EncoderLayer(nn.Module):
    """
    Single Transformer Encoder Layer.

    Applies two sublayers in Pre-Norm style:
        x = x + SelfAttention(Norm(x))
        x = x + FFN(Norm(x))

    The attention module is selected based on config.attention_type:
        "MHA" -> MultiHeadAttention
        "GQA" -> GroupedQueryAttention

    The norm module is selected based on config.norm_class:
        LayerNorm -> standard layer normalization
        RMSNorm   -> RMS normalization (C4)
    """

    def __init__(self, config: TransformerConfig, rope=None):
        """
        Args:
            config: TransformerConfig instance
            rope:   RotaryPositionalEmbedding instance or None.
                    Shared across all layers, created by the parent Encoder.
        """
        super().__init__()

        # Build attention module based on config
        if config.attention_type == "MHA":
            self.self_attn = MultiHeadAttention(
                d_model=config.d_model,
                num_heads=config.num_heads,
                dropout=config.dropout,
                rope=rope
            )
        elif config.attention_type == "GQA":
            self.self_attn = GroupedQueryAttention(
                d_model=config.d_model,
                num_heads=config.num_heads,
                num_kv_heads=config.num_kv_heads,
                dropout=config.dropout,
                rope=rope
            )
        else:
            raise ValueError(
                f"attention_type must be MHA or GQA, got {config.attention_type}"
            )

        self.ffn   = FeedForward(config)

        # Two norm instances, one per sublayer.
        # norm_class is LayerNorm or RMSNorm depending on config.
        self.norm1 = config.norm_class(config.d_model)
        self.norm2 = config.norm_class(config.d_model)

        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        src_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            x:        (Batch, SeqLen, d_model)
            src_mask: (Batch, 1, 1, SeqLen) padding mask, 1 for real tokens,
                      0 for padding

        Returns:
            (Batch, SeqLen, d_model)
        """
        # Sublayer 1: Pre-Norm self-attention + residual
        # norm1 is applied to x before attention.
        # In self-attention query, key and value all come from the same source.
        normed_x    = self.norm1(x)
        attn_out, _ = self.self_attn(normed_x, normed_x, normed_x, mask=src_mask)
        x = x + self.dropout(attn_out)

        # Sublayer 2: Pre-Norm FFN + residual
        x = x + self.dropout(self.ffn(self.norm2(x)))

        return x
    
class DecoderLayer(nn.Module):
    """
    Single Transformer Decoder Layer.

    Applies three sublayers in Pre-Norm style:
        x = x + MaskedSelfAttention(Norm(x))
        x = x + CrossAttention(Norm(x), enc_output, enc_output)
        x = x + FFN(Norm(x))

    Sublayer 1: masked self-attention over decoder sequence.
                Causal mask prevents attending to future positions.
    Sublayer 2: cross-attention where decoder queries attend to
                encoder key/value outputs.
    Sublayer 3: position-wise FFN.
    """

    def __init__(self, config: TransformerConfig, rope=None):
        """
        Args:
            config: TransformerConfig instance
            rope:   RotaryPositionalEmbedding instance or None.
                    Same shared instance as used in the encoder.
        """
        super().__init__()

        # Sublayer 1: masked self-attention
        if config.attention_type == "MHA":
            self.self_attn = MultiHeadAttention(
                d_model=config.d_model,
                num_heads=config.num_heads,
                dropout=config.dropout,
                rope=rope
            )
            # Sublayer 2: cross-attention
            # Cross-attention always uses MHA style regardless of config
            # because GQA's KV reduction applies to self-attention.
            # The encoder output is the KV source, so we use a separate
            # attention module with full heads for cross-attention.
            self.cross_attn = MultiHeadAttention(
                d_model=config.d_model,
                num_heads=config.num_heads,
                dropout=config.dropout,
                rope=rope    # Apply RoPE to cross-attention for relative position alignment
            )
        elif config.attention_type == "GQA":
            self.self_attn = GroupedQueryAttention(
                d_model=config.d_model,
                num_heads=config.num_heads,
                num_kv_heads=config.num_kv_heads,
                dropout=config.dropout,
                rope=rope
            )
            self.cross_attn = MultiHeadAttention(
                d_model=config.d_model,
                num_heads=config.num_heads,
                dropout=config.dropout,
                rope=rope    # Apply RoPE to cross-attention for relative position alignment
            )
        else:
            raise ValueError(
                f"attention_type must be MHA or GQA, got {config.attention_type}"
            )

        self.ffn = FeedForward(config)

        # Three norm instances, one per sublayer.
        self.norm1 = config.norm_class(config.d_model)
        self.norm2 = config.norm_class(config.d_model)
        self.norm3 = config.norm_class(config.d_model)

        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        enc_output: torch.Tensor,
        src_mask: torch.Tensor = None,
        tgt_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            x:          (Batch, SeqLen_tgt, d_model)  decoder input
            enc_output: (Batch, SeqLen_src, d_model)  encoder output
            src_mask:   (Batch, 1, 1, SeqLen_src)     padding mask for encoder output
            tgt_mask:   (Batch, 1, SeqLen_tgt, SeqLen_tgt)  causal + padding mask

        Returns:
            (Batch, SeqLen_tgt, d_model)
        """
        # Sublayer 1: Pre-Norm masked self-attention + residual
        # tgt_mask is causal so position i cannot attend to positions > i.
        normed_x    = self.norm1(x)
        attn_out, _ = self.self_attn(normed_x, normed_x, normed_x, mask=tgt_mask)
        x = x + self.dropout(attn_out)

        # Sublayer 2: Pre-Norm cross-attention + residual
        # Query comes from the decoder (normed).
        # Key and Value come from enc_output (NOT normed here,
        # it was already normed inside the final encoder norm).
        normed_x     = self.norm2(x)
        cross_out, _ = self.cross_attn(normed_x, enc_output, enc_output, mask=src_mask)
        x = x + self.dropout(cross_out)

        # Sublayer 3: Pre-Norm FFN + residual
        x = x + self.dropout(self.ffn(self.norm3(x)))

        return x

class Encoder(nn.Module):
    """
    Transformer Encoder Stack.

    Embeds source tokens, adds positional encoding (if sinusoidal),
    and passes through N identical encoder layers.
    Ends with a final LayerNorm/RMSNorm before returning to the decoder.

    If using RoPE, no positional encoding is added here; instead,
    a shared RotaryPositionalEmbedding instance is passed to each layer.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config

        # Source token embedding table.
        # Shape: (src_vocab_size, d_model)
        self.embedding = nn.Embedding(config.src_vocab_size, config.d_model)

        # Positional encoding module.
        # Only created if using sinusoidal PE. If using RoPE, this is None.
        if config.positional_encoding_type == "sinusoidal":
            self.pos_encoding = SinusoidalPositionalEncoding(
                d_model=config.d_model,
                max_len=config.max_seq_len,
                dropout=config.dropout
            )
        else:
            self.pos_encoding = None

        # RoPE module.
        # Only created if using RoPE. Shared across all layers.
        if config.positional_encoding_type == "rope":
            self.rope = RotaryPositionalEmbedding(
                d_head=config.d_model // config.num_heads,
                max_seq_len=config.max_seq_len
            )
        else:
            self.rope = None

        # Stack of N encoder layers.
        # Each layer receives the shared rope instance (or None).
        self.layers = nn.ModuleList([
            EncoderLayer(config, rope=self.rope)
            for _ in range(config.num_layers)
        ])

        # Final norm after the stack (standard in Pre-Norm transformers).
        self.final_norm = config.norm_class(config.d_model)

        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            src:      (Batch, SeqLen_src) token IDs
            src_mask: (Batch, 1, 1, SeqLen_src) padding mask

        Returns:
            (Batch, SeqLen_src, d_model) encoded representations
        """
        # 1. Token embedding scaled by sqrt(d_model) as in Attention Is All You Need Sec 3.4
        # (B, S) -> (B, S, d_model)
        x = self.embedding(src) * math.sqrt(self.config.d_model)

        # 2. Add positional encoding (only if sinusoidal)
        if self.pos_encoding is not None:
            x = self.pos_encoding(x)

        # Dropout on the embedded + positioned input
        x = self.dropout(x)

        # 3. Pass through N encoder layers
        for layer in self.layers:
            x = layer(x, src_mask=src_mask)

        # 4. Final normalization
        x = self.final_norm(x)

        return x
    
class Decoder(nn.Module):
    """
    Transformer Decoder Stack.

    Embeds target tokens, adds positional encoding (if sinusoidal),
    and passes through N identical decoder layers.
    Each decoder layer attends to its own previous outputs (masked self-attn)
    and to the encoder output (cross-attn).
    Ends with a final LayerNorm/RMSNorm before the output projection.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config

        # Target token embedding table.
        # Separate from source embedding because vocabularies differ
        # (binary cipher tokens vs English subword tokens).
        self.embedding = nn.Embedding(config.tgt_vocab_size, config.d_model)

        # Positional encoding module (sinusoidal only).
        if config.positional_encoding_type == "sinusoidal":
            self.pos_encoding = SinusoidalPositionalEncoding(
                d_model=config.d_model,
                max_len=config.max_seq_len,
                dropout=config.dropout
            )
        else:
            self.pos_encoding = None

        # RoPE module (shared with encoder).
        # We reuse the SAME rope instance logic here, but technically
        # the decoder could have its own. For simplicity and consistency
        # with standard implementations, we create a fresh one here
        # with the same hyperparameters.
        if config.positional_encoding_type == "rope":
            self.rope = RotaryPositionalEmbedding(
                d_head=config.d_model // config.num_heads,
                max_seq_len=config.max_seq_len
            )
        else:
            self.rope = None

        # Stack of N decoder layers.
        self.layers = nn.ModuleList([
            DecoderLayer(config, rope=self.rope)
            for _ in range(config.num_layers)
        ])

        # Final norm after the stack.
        self.final_norm = config.norm_class(config.d_model)

        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        enc_output: torch.Tensor,
        src_mask: torch.Tensor = None,
        tgt_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            tgt:        (Batch, SeqLen_tgt) target token IDs (shifted right)
            enc_output: (Batch, SeqLen_src, d_model) encoder output
            src_mask:   (Batch, 1, 1, SeqLen_src) padding mask for encoder output
            tgt_mask:   (Batch, 1, SeqLen_tgt, SeqLen_tgt) causal + padding mask

        Returns:
            (Batch, SeqLen_tgt, d_model) decoded representations
        """
        # 1. Token embedding scaled by sqrt(d_model) as in Attention Is All You Need Sec 3.4
        # (B, S_tgt) -> (B, S_tgt, d_model)
        x = self.embedding(tgt) * math.sqrt(self.config.d_model)

        # 2. Add positional encoding (only if sinusoidal)
        if self.pos_encoding is not None:
            x = self.pos_encoding(x)

        x = self.dropout(x)

        # 3. Pass through N decoder layers
        for layer in self.layers:
            x = layer(
                x,
                enc_output=enc_output,
                src_mask=src_mask,
                tgt_mask=tgt_mask
            )

        # 4. Final normalization
        x = self.final_norm(x)

        return x
    
class EncoderDecoderTransformer(nn.Module):
    """
    Full Encoder-Decoder Transformer for sequence-to-sequence tasks.

    Wires together:
        Encoder: embeds and encodes source sequence
        Decoder: embeds, decodes using encoder output, produces logits
        Output projection: maps d_model -> tgt_vocab_size

    Designed to be fully config-driven. Switching between C1 to C5
    requires only changing the TransformerConfig passed in.

    Forward pass (training):
        src -> encoder -> enc_output
        tgt (shifted right) -> decoder(enc_output) -> logits

    At inference time, the decoder is called autoregressively,
    one token at a time, until EOS or max_seq_len is reached.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config

        self.encoder = Encoder(config)
        self.decoder = Decoder(config)

        # Projects decoder output to vocabulary logits.
        # (B, S_tgt, d_model) -> (B, S_tgt, tgt_vocab_size)
        self.output_projection = nn.Linear(
            config.d_model, config.tgt_vocab_size, bias=False
        )

        # Initialize parameters.
        self._init_weights()

    def _init_weights(self):
        """
        Initialize weights using Xavier uniform for linear layers
        and normal distribution for embeddings.

        Xavier uniform keeps the variance of activations consistent
        across layers, which is important for stable training in
        deep networks.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def encode(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Run the encoder on the source sequence.

        Separated from forward() so that during inference we can
        encode once and then decode autoregressively multiple times
        without recomputing the encoder output.

        Args:
            src:      (Batch, SeqLen_src) source token IDs
            src_mask: (Batch, 1, 1, SeqLen_src)

        Returns:
            (Batch, SeqLen_src, d_model)
        """
        return self.encoder(src, src_mask=src_mask)

    def decode(
        self,
        tgt: torch.Tensor,
        enc_output: torch.Tensor,
        src_mask: torch.Tensor = None,
        tgt_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Run the decoder on the target sequence given encoder output.

        Args:
            tgt:        (Batch, SeqLen_tgt) target token IDs
            enc_output: (Batch, SeqLen_src, d_model)
            src_mask:   (Batch, 1, 1, SeqLen_src)
            tgt_mask:   (Batch, 1, SeqLen_tgt, SeqLen_tgt)

        Returns:
            (Batch, SeqLen_tgt, d_model)
        """
        return self.decoder(tgt, enc_output, src_mask=src_mask, tgt_mask=tgt_mask)

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: torch.Tensor = None,
        tgt_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Full forward pass for training.

        During training, the full target sequence (shifted right) is fed
        to the decoder in parallel (teacher forcing). At inference,
        use encode() and decode() separately for autoregressive generation.

        Args:
            src:      (Batch, SeqLen_src) source token IDs
            tgt:      (Batch, SeqLen_tgt) target token IDs, shifted right
                      (starts with BOS token, does not include EOS)
            src_mask: (Batch, 1, 1, SeqLen_src)   if None, no masking
            tgt_mask: (Batch, 1, SeqLen_tgt, SeqLen_tgt)  if None, no masking

        Returns:
            logits: (Batch, SeqLen_tgt, tgt_vocab_size)
                    raw unnormalized scores over target vocabulary.
                    Pass through softmax for probabilities or directly
                    into CrossEntropyLoss during training.
        """
        # 1. Encode source sequence
        enc_output = self.encode(src, src_mask=src_mask)

        # 2. Decode with encoder output
        dec_output = self.decode(tgt, enc_output, src_mask=src_mask, tgt_mask=tgt_mask)

        # 3. Project to vocabulary logits
        # (B, S_tgt, d_model) -> (B, S_tgt, tgt_vocab_size)
        logits = self.output_projection(dec_output)

        return logits

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
if __name__ == "__main__":
    torch.manual_seed(0)

    # ================================================================
    # UTILITY SETUP
    # ================================================================

    def print_section(title):
        print("\n" + "=" * 50)
        print(title)
        print("=" * 50 + "\n")

    B        = 2
    S_src    = 20
    S_tgt    = 15
    pad_idx  = 0

    # ================================================================
    # MASK TESTS
    # ================================================================
    print_section("MASK TESTS")

    # Test 1 source mask shape and values
    src = torch.randint(1, 100, (B, S_src))
    src[0, -3:] = pad_idx    # last 3 positions of batch 0 are padding

    src_mask = make_src_mask(src, pad_idx=pad_idx)
    print("=== make_src_mask ===")
    print(f"src shape:      {tuple(src.shape)}")
    print(f"src_mask shape: {tuple(src_mask.shape)}")
    assert src_mask.shape == (B, 1, 1, S_src)
    assert src_mask[0, 0, 0, -3:].sum() == 0, "padding positions should be 0"
    assert src_mask[0, 0, 0, :-3].sum() == S_src - 3, "real positions should be 1"
    assert src_mask[1, 0, 0, :].sum() == S_src, "batch 1 has no padding"
    print("shape OK")
    print("padding positions are 0 OK")
    print("real positions are 1 OK\n")

    # Test 2 target mask shape, causality and padding
    tgt = torch.randint(1, 100, (B, S_tgt))
    tgt[0, -2:] = pad_idx    # last 2 positions of batch 0 are padding

    tgt_mask = make_tgt_mask(tgt, pad_idx=pad_idx)
    print("=== make_tgt_mask ===")
    print(f"tgt shape:      {tuple(tgt.shape)}")
    print(f"tgt_mask shape: {tuple(tgt_mask.shape)}")
    assert tgt_mask.shape == (B, 1, S_tgt, S_tgt)

    # Check lower triangular structure (causality)
    # Upper triangle must be all zeros
    upper_triangle = tgt_mask[0, 0].triu(diagonal=1)
    assert upper_triangle.sum() == 0, "upper triangle must be zero (causal mask)"
    print("causal structure OK")

    # Check padding positions are masked out in all rows
    assert tgt_mask[0, 0, :, -2:].sum() == 0, "padding columns must be zero"
    print("padding columns are zero OK")

    # Print the mask for batch 0 to visually verify
    print(f"\ntgt_mask[batch=0, head=0] (expect lower triangular, last 2 cols zero):")
    print(tgt_mask[0, 0].int())
    print()

    # ================================================================
    # FEEDFORWARD TESTS
    # ================================================================
    print_section("FEEDFORWARD TESTS")

    config = TransformerConfig.C1(
        d_model=256,
        num_heads=8,
        num_layers=4,
        d_ff=1024,
        src_vocab_size=512,
        tgt_vocab_size=512
    )

    ffn = FeedForward(config)
    x   = torch.randn(B, S_src, config.d_model)
    out = ffn(x)

    # Test 3 feedforward shape
    print("=== FeedForward ===")
    print(f"input:  {tuple(x.shape)}")
    print(f"output: {tuple(out.shape)}")
    assert out.shape == (B, S_src, config.d_model)
    print("shape OK")

    # Parameter count check
    expected_params = (
        config.d_model * config.d_ff + config.d_ff +    # linear1 weight + bias
        config.d_ff * config.d_model + config.d_model    # linear2 weight + bias
    )
    actual_params = sum(p.numel() for p in ffn.parameters())
    print(f"expected parameters: {expected_params}")
    print(f"actual parameters:   {actual_params}")
    assert actual_params == expected_params
    print("parameter count OK\n")

    # ================================================================
    # ENCODER LAYER TESTS
    # ================================================================
    print_section("ENCODER LAYER TESTS")

    enc_layer = EncoderLayer(config, rope=None)
    x         = torch.randn(B, S_src, config.d_model)

    # Test 4 encoder layer shape without mask
    out = enc_layer(x, src_mask=None)
    print("=== EncoderLayer, no mask ===")
    print(f"input:  {tuple(x.shape)}")
    print(f"output: {tuple(out.shape)}")
    assert out.shape == (B, S_src, config.d_model)
    print("shape OK\n")

    # Test 5 encoder layer shape with mask
    out_masked = enc_layer(x, src_mask=src_mask)
    print("=== EncoderLayer, with src_mask ===")
    print(f"output: {tuple(out_masked.shape)}")
    assert out_masked.shape == (B, S_src, config.d_model)
    print("shape OK\n")

    # ================================================================
    # DECODER LAYER TESTS
    # ================================================================
    print_section("DECODER LAYER TESTS")

    dec_layer  = DecoderLayer(config, rope=None)
    x_dec      = torch.randn(B, S_tgt, config.d_model)
    enc_output = torch.randn(B, S_src, config.d_model)

    # Test 6 decoder layer shape
    out_dec = dec_layer(x_dec, enc_output, src_mask=src_mask, tgt_mask=tgt_mask)
    print("=== DecoderLayer ===")
    print(f"decoder input:   {tuple(x_dec.shape)}")
    print(f"encoder output:  {tuple(enc_output.shape)}")
    print(f"decoder output:  {tuple(out_dec.shape)}")
    assert out_dec.shape == (B, S_tgt, config.d_model)
    print("shape OK\n")

    # ================================================================
    # FULL TRANSFORMER TESTS ACROSS ALL CONFIGS
    # ================================================================
    print_section("FULL TRANSFORMER TESTS (C1 to C5)")

    configs = {
        "C1": TransformerConfig.C1,
        "C2": TransformerConfig.C2,
        "C3": TransformerConfig.C3,
        "C4": TransformerConfig.C4,
        "C5": TransformerConfig.C5,
    }

    common_kwargs = dict(
        d_model=256,
        num_heads=8,
        num_layers=4,
        d_ff=1024,
        src_vocab_size=512,
        tgt_vocab_size=512,
        max_seq_len=512
    )

    # Source and target token sequences (no padding for simplicity here)
    src_tokens = torch.randint(1, 512, (B, S_src))
    tgt_tokens = torch.randint(1, 512, (B, S_tgt))

    src_mask_full = make_src_mask(src_tokens, pad_idx=0)
    tgt_mask_full = make_tgt_mask(tgt_tokens, pad_idx=0)

    print(f"{'Config':<8} {'Params':>12}  {'Output Shape':<25} {'Status'}")
    print("-" * 60)

    for name, config_fn in configs.items():
        cfg   = config_fn(**common_kwargs)
        model = EncoderDecoderTransformer(cfg)
        model.eval()

        with torch.no_grad():
            logits = model(src_tokens, tgt_tokens, src_mask_full, tgt_mask_full)

        assert logits.shape == (B, S_tgt, cfg.tgt_vocab_size), (
            f"{name}: expected logits shape {(B, S_tgt, cfg.tgt_vocab_size)}, "
            f"got {tuple(logits.shape)}"
        )

        print(
            f"{name:<8} {model.count_parameters():>12,}  "
            f"{str(tuple(logits.shape)):<25} OK"
        )

    # ================================================================
    # GRADIENT FLOW TEST
    # ================================================================
    print_section("GRADIENT FLOW TEST")

    # Use C1 for the gradient check
    cfg   = TransformerConfig.C1(**common_kwargs)
    model = EncoderDecoderTransformer(cfg)
    model.train()

    logits = model(src_tokens, tgt_tokens, src_mask_full, tgt_mask_full)

    # Dummy loss: sum of all logits
    loss = logits.sum()
    loss.backward()

    # Test 7 no None gradients
    none_grads = [
        name for name, p in model.named_parameters()
        if p.requires_grad and p.grad is None
    ]
    print("=== Gradient flow check (C1) ===")
    if none_grads:
        print(f"parameters with None gradients: {none_grads}")
    else:
        print("all parameters received gradients OK")
    assert len(none_grads) == 0, f"None gradients found: {none_grads}"

    # Test 8 no NaN gradients
    nan_grads = [
        name for name, p in model.named_parameters()
        if p.requires_grad and p.grad is not None and torch.isnan(p.grad).any()
    ]
    if nan_grads:
        print(f"parameters with NaN gradients: {nan_grads}")
    else:
        print("no NaN gradients OK")
    assert len(nan_grads) == 0, f"NaN gradients found: {nan_grads}"

    # ================================================================
    # CONFIG SUMMARY
    # ================================================================
    print_section("CONFIGURATION SUMMARY")

    header = f"{'Config':<8} {'Attention':<8} {'Positional':<14} {'Norm':<12} {'Params':>12}"
    print(header)
    print("-" * 60)

    for name, config_fn in configs.items():
        cfg   = config_fn(**common_kwargs)
        model = EncoderDecoderTransformer(cfg)
        print(
            f"{name:<8} "
            f"{cfg.attention_type:<8} "
            f"{cfg.positional_encoding_type:<14} "
            f"{cfg.norm_class.__name__:<12} "
            f"{model.count_parameters():>12,}"
        )

    print("ALL TESTS PASSED")