import torch
import torch.nn as nn
import math

class SinusoidalPositionalEncoding(nn.Module):
    """
    Sinusoidal Positional Encoding from 'Attention Is All You Need'.
    
    Adds fixed (non-learned) sin/cos positional signals to token embeddings.
    Each position gets a unique pattern across the d_model dimensions,
    allowing the model to distinguish token order.
    
    Applied once at the embedding layer, before the encoder/decoder stack.
    """
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        """
        Args:
            d_model:  embedding dimension, must match token embedding size
            max_len:  maximum sequence length we ever expect to see
            dropout:  applied to the sum of token embeddings + PE
        """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Build the PE table of shape (max_len, d_model).
        # We will register it as a buffer so it moves to the right device
        # automatically with model.to(device), but is NOT a learned parameter.
        pe = torch.zeros(max_len, d_model)

        # position: (max_len, 1)
        # Each row index is the token's position in the sequence.
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # div_term: (d_model // 2,)
        # These are the frequency denominators 1 / 10000^(2i / d_model).
        # We compute in log-space for numerical stability:
        #   exp( -2i/d_model * log(10000) )  ==  1 / 10000^(2i/d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        # Fill even columns with sin, odd columns with cos.
        # position * div_term broadcasts: (max_len, 1) * (d_model//2,) -> (max_len, d_model//2)
        pe[:, 0::2] = torch.sin(position * div_term)  # columns 0, 2, 4, ...
        pe[:, 1::2] = torch.cos(position * div_term)  # columns 1, 3, 5, ...

        # Add a batch dimension so broadcasting works in forward:
        # (max_len, d_model) -> (1, max_len, d_model)
        pe = pe.unsqueeze(0)

        # register_buffer: not a parameter (no gradient), but part of model state.
        # Will be saved/loaded with state_dict and moved by .to(device).
        self.register_buffer("pe", pe)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to token embeddings.

        Args:
            x: token embeddings of shape (Batch, SeqLen, d_model)

        Returns:
            Tensor of same shape (Batch, SeqLen, d_model) with PE added and
            dropout applied.
        """
        # self.pe is (1, max_len, d_model).
        # We slice [:, :x.size(1), :] to match the actual sequence length,
        # which may be shorter than max_len.
        # Broadcasting handles the batch dimension automatically.
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# class RotaryPositionalEmbedding(nn.Module):
#     """
#     Rotary Position Embedding (RoPE) from 'RoFormer'.

#     Instead of adding positional signals to embeddings, RoPE rotates
#     the Query and Key vectors inside each attention layer by an angle
#     proportional to their absolute position. The dot product Q^T K then
#     naturally encodes relative position.

#     Applied inside the attention forward pass, to Q and K only (not V),
#     after the head-split reshape.
#     """
#     def __init__(self, d_head: int, max_seq_len: int = 5000, base: int = 10000):
#         """
#         Args:
#             d_head:      dimension of each attention head (d_model // num_heads)
#             max_seq_len: maximum sequence length to precompute cache for
#             base:        frequency base, 10000 in the original RoPE paper.
#                          Some models (e.g. LLaMA-3) use larger values like
#                          500000 to extend context length.
#         """
#         super().__init__()
#         self.d_head = d_head

#         # Compute inverse frequencies, one per pair of dimensions.
#         # Shape: (d_head // 2,)
#         # theta_i = 1 / base^(2i / d_head) for i in 0, 1, ..., d_head//2 - 1
#         # Same log-space trick as sinusoidal PE for numerical stability.
#         inv_freq = 1.0 / (
#             base ** (torch.arange(0, d_head, 2).float() / d_head)
#         )

#         # We register inv_freq as a buffer so it moves to the right device
#         # automatically, but is not a learned parameter.
#         self.register_buffer("inv_freq", inv_freq)

#         # Precompute and cache cos/sin for all positions up to max_seq_len.
#         # This avoids recomputing them on every forward pass.
#         self._build_cache(max_seq_len)

#     def _build_cache(self, max_seq_len: int):
#         """
#         Precompute cos and sin tables up to max_seq_len.

#         cos/sin shape: (1, 1, max_seq_len, d_head)
#         The (1, 1, ...) leading dims broadcast over (Batch, num_heads, ...).
#         """
#         # positions: (max_seq_len,)
#         t = torch.arange(max_seq_len, device=self.inv_freq.device).float()

#         # Outer product: each position times each frequency.
#         # (max_seq_len,) outer (d_head//2,) -> (max_seq_len, d_head//2)
#         freqs = torch.outer(t, self.inv_freq)

#         # Each position's angle vector has d_head//2 values.
#         # We need d_head values to cover all dimensions, so we concatenate
#         # freqs with itself: (max_seq_len, d_head//2) -> (max_seq_len, d_head)
#         # This means dim 0 and dim 1 get the same frequency, dim 2 and dim 3
#         # get the same frequency, etc. That's exactly what the rotation needs.
#         emb = torch.cat([freqs, freqs], dim=-1)

#         # Add (1, 1, ...) batch and head dims for broadcasting.
#         # Final shape: (1, 1, max_seq_len, d_head)
#         self.register_buffer("cos_cache", emb.cos().unsqueeze(0).unsqueeze(0))
#         self.register_buffer("sin_cache", emb.sin().unsqueeze(0).unsqueeze(0))
#     def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
#         """
#         Rotate the input vector by 90 degrees within each consecutive pair.

#         For x = [q0, q1, q2, q3, q4, q5, ...]
#         Returns  [-q_{d/2}, ..., -q_{d-1}, q0, ..., q_{d/2 - 1}]

#         This is the 90-degree rotation that, when combined with cos/sin
#         scaling, implements the full 2D rotation for each pair.

#         Args:
#             x: (..., d_head)
#         Returns:
#             (..., d_head)
#         """
#         # Split into first and second halves along the last dimension.
#         # x1: (..., d_head//2) contains dims [q0, q1, ..., q_{d/2-1}]
#         # x2: (..., d_head//2) contains dims [q_{d/2}, ..., q_{d-1}]
#         x1 = x[..., : self.d_head // 2]
#         x2 = x[..., self.d_head // 2 :]
#         return torch.cat([-x2, x1], dim=-1)

#     def forward(self, x: torch.Tensor, seq_len: int = None) -> torch.Tensor:
#         """
#         Apply rotary position embedding to Q or K.

#         Call this separately for Q and for K inside the attention forward pass,
#         before the attention score computation. Do NOT apply to V.

#         Args:
#             x:       (Batch, num_heads, SeqLen, d_head)
#             seq_len: actual sequence length. If None, inferred from x.size(2).

#         Returns:
#             Rotated tensor of same shape (Batch, num_heads, SeqLen, d_head).
#         """
#         if seq_len is None:
#             seq_len = x.size(2)

#         # Slice the precomputed cache to the actual sequence length.
#         # cos/sin shape: (1, 1, seq_len, d_head) -> broadcasts over (B, num_heads)
#         cos = self.cos_cache[:, :, :seq_len, :]
#         sin = self.sin_cache[:, :, :seq_len, :]

#         # Apply the rotation:
#         # x * cos  ->  scales original vector by cos
#         # rotate_half(x) * sin  ->  scales 90-degree-rotated vector by sin
#         # Sum implements the full 2D rotation for all pairs simultaneously.
#         return (x * cos) + (self._rotate_half(x) * sin)

class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, d_head: int, max_seq_len: int = 5000, base: int = 10000):
        super().__init__()

        self.d_head = d_head

        inv_freq = 1.0 / (
            base ** (torch.arange(0, d_head, 2).float() / d_head)
        )

        self.register_buffer("inv_freq", inv_freq)

        t = torch.arange(max_seq_len, device=inv_freq.device).float()
        freqs = torch.outer(t, inv_freq)

        self.register_buffer("cos_cache", freqs.cos())
        self.register_buffer("sin_cache", freqs.sin())

    def _rotate_half(self, x):
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]

        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    def forward(self, x):
        seq_len = x.size(2)

        cos = self.cos_cache[:seq_len]
        sin = self.sin_cache[:seq_len]

        cos = cos.repeat_interleave(2, dim=-1)
        sin = sin.repeat_interleave(2, dim=-1)

        return x * cos + self._rotate_half(x) * sin
    
if __name__ == "__main__":
    torch.manual_seed(0)

    # ================================================================
    # SINUSOIDAL PE TESTS
    # ================================================================
    print("=" * 50)
    print("SINUSOIDAL PE TESTS")
    print("=" * 50 + "\n")

    d_model = 512
    max_len = 5000
    B, S = 2, 50

    spe = SinusoidalPositionalEncoding(d_model=d_model, max_len=max_len, dropout=0.0)

    # Test 1 basic shape check
    x = torch.randn(B, S, d_model)
    out = spe(x)
    print("=== Sinusoidal PE, basic shapes ===")
    print(f"input:  {tuple(x.shape)}")
    print(f"output: {tuple(out.shape)}")
    assert out.shape == (B, S, d_model)
    print("shapes OK\n")

    # Test 2 no parameters check
    num_params = sum(p.numel() for p in spe.parameters())
    print("=== Sinusoidal PE, no learnable parameters ===")
    print(f"learnable parameter count: {num_params}")
    assert num_params == 0
    print("no learnable parameters OK\n")

    # Test 3 known values check
    # At position 0, even columns should be sin(0)=0, odd columns should be cos(0)=1
    # At position 1, column 0 should be sin(1 * 1/10000^0) = sin(1) ~ 0.8415
    print("=== Sinusoidal PE, known values ===")
    pe_table = spe.pe[0]   # (max_len, d_model), remove batch dim

    print(f"pe[pos=0, col=0] (expect sin(0)=0.0000):  {pe_table[0, 0].item():.4f}")
    print(f"pe[pos=0, col=1] (expect cos(0)=1.0000):  {pe_table[0, 1].item():.4f}")
    print(f"pe[pos=1, col=0] (expect sin(1)=0.8415):  {pe_table[1, 0].item():.4f}")

    assert torch.isclose(pe_table[0, 0], torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(pe_table[0, 1], torch.tensor(1.0), atol=1e-6)
    assert torch.isclose(pe_table[1, 0], torch.tensor(0.8415), atol=1e-3)
    print("known values OK\n")

    # Test 4 uniqueness check
    # Every position should have a unique encoding vector
    # We check this by verifying no two rows of the PE table are identical
    print("=== Sinusoidal PE, uniqueness across positions ===")
    pe_slice = spe.pe[0, :100, :]   # check first 100 positions
    for i in range(100):
        for j in range(i + 1, 100):
            assert not torch.allclose(pe_slice[i], pe_slice[j], atol=1e-4), (
                f"positions {i} and {j} have identical encodings"
            )
    print("all 100 positions have unique encodings OK\n")

    # Test 5 visual pattern
    # Print first 4 positions, first 8 dims to visually confirm sin/cos alternation
    print("=== Sinusoidal PE, visual pattern (first 4 positions, first 8 dims) ===")
    print("(columns alternate between sin and cos, frequencies decrease left to right)")
    print(pe_table[:4, :8])
    print()

    # ================================================================
    # ROPE TESTS
    # ================================================================
    print("=" * 50)
    print("ROPE TESTS")
    print("=" * 50 + "\n")

    d_head = 64
    num_heads = 8
    max_seq_len = 5000

    rope = RotaryPositionalEmbedding(d_head=d_head, max_seq_len=max_seq_len)

    # Test 6 basic shape check
    B, S = 2, 10
    q = torch.randn(B, num_heads, S, d_head)
    k = torch.randn(B, num_heads, S, d_head)

    q_rot = rope(q)
    k_rot = rope(k)

    print("=== RoPE, basic shapes ===")
    print(f"input Q:    {tuple(q.shape)}")
    print(f"rotated Q:  {tuple(q_rot.shape)}")
    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape
    print("shapes OK\n")

    # Test 7 no parameters check
    num_params = sum(p.numel() for p in rope.parameters())
    print("=== RoPE, no learnable parameters ===")
    print(f"learnable parameter count: {num_params}")
    assert num_params == 0
    print("no learnable parameters OK\n")

    # Test 8 norm preservation check
    # Rotation should not change the magnitude of the vector.
    # ||R_m * q|| == ||q|| for any position m.
    print("=== RoPE, norm preservation ===")
    q_norms_before = torch.norm(q, dim=-1)
    q_norms_after  = torch.norm(q_rot, dim=-1)
    print(f"mean norm before rotation: {q_norms_before.mean().item():.4f}")
    print(f"mean norm after rotation:  {q_norms_after.mean().item():.4f}")
    assert torch.allclose(q_norms_before, q_norms_after, atol=1e-5), (
        "RoPE changed vector norms, rotation is not norm-preserving"
    )
    print("norm preservation OK\n")

    # Test 9 relative position property
    # This is the key mathematical guarantee of RoPE.
    # The dot product of rotated Q at position m with rotated K at position n
    # should equal the dot product of rotated Q at position (m+delta) with
    # rotated K at position (n+delta) for any delta, when using the same
    # underlying Q and K vectors.
    # We verify: dot(q_rot[pos=0], k_rot[pos=1]) == dot(q_rot[pos=4], k_rot[pos=5])
    # since both pairs have the same relative offset of 1.
    print("=== RoPE, relative position property ===")

    # Use a single head and single batch element for clarity.
    # Create a controlled 4-dimensional example (2 pairs).
    d_small = 4
    rope_small = RotaryPositionalEmbedding(d_head=d_small, max_seq_len=100)

    q_small = torch.randn(1, 1, 10, d_small)
    k_small = torch.randn(1, 1, 10, d_small)

    q_small_rot = rope_small(q_small)
    k_small_rot = rope_small(k_small)

    # We pick the same q vector at two different absolute positions and
    # the same k vector shifted by the same relative offset.
    # dot(q@pos0, k@pos1) vs dot(q@pos4, k@pos5) -> same relative offset of 1
    # Note: values won't be equal because q_small[pos0] != q_small[pos4].
    # The correct test: fix the SAME q and k vectors, apply rotation at
    # different absolute positions, check dot product only depends on relative gap.

    # Build identical q and k vectors, apply rope at positions m and m+1
    q_vec = torch.randn(1, 1, 1, d_small)   # one token
    k_vec = torch.randn(1, 1, 1, d_small)

    # To test at position m, we embed q_vec/k_vec in a sequence at that position.
    # We build a sequence of length max_pos and put our vector at position m.
    def dot_at_positions(q_vec, k_vec, pos_q, pos_k, rope_module):
        """
        Rotate q_vec as if it were at pos_q, k_vec as if at pos_k,
        return their dot product.
        """
        max_pos = max(pos_q, pos_k) + 1
        q_seq = torch.zeros(1, 1, max_pos, d_small)
        k_seq = torch.zeros(1, 1, max_pos, d_small)
        q_seq[:, :, pos_q, :] = q_vec
        k_seq[:, :, pos_k, :] = k_vec
        q_rot_seq = rope_module(q_seq)
        k_rot_seq = rope_module(k_seq)
        return (q_rot_seq[:, :, pos_q, :] * k_rot_seq[:, :, pos_k, :]).sum().item()

    # Same relative offset (delta=3) at two different absolute positions
    dot_0_3  = dot_at_positions(q_vec, k_vec, pos_q=0, pos_k=3,  rope_module=rope_small)
    dot_5_8  = dot_at_positions(q_vec, k_vec, pos_q=5, pos_k=8,  rope_module=rope_small)
    dot_10_13 = dot_at_positions(q_vec, k_vec, pos_q=10, pos_k=13, rope_module=rope_small)

    print(f"dot(q@0,  k@3):  {dot_0_3:.6f}")
    print(f"dot(q@5,  k@8):  {dot_5_8:.6f}")
    print(f"dot(q@10, k@13): {dot_10_13:.6f}")
    assert abs(dot_0_3 - dot_5_8) < 1e-5, (
        "RoPE dot products differ for same relative offset at different absolute positions"
    )
    assert abs(dot_0_3 - dot_10_13) < 1e-5, (
        "RoPE dot products differ for same relative offset at different absolute positions"
    )
    print("relative position property OK\n")

    # Test 10 different offsets give different dot products
    # Different relative offsets should (in general) give different dot products.
    dot_0_1 = dot_at_positions(q_vec, k_vec, pos_q=0, pos_k=1, rope_module=rope_small)
    dot_0_2 = dot_at_positions(q_vec, k_vec, pos_q=0, pos_k=2, rope_module=rope_small)
    print("=== RoPE, different offsets give different dot products ===")
    print(f"dot(q@0, k@1) offset=1: {dot_0_1:.6f}")
    print(f"dot(q@0, k@2) offset=2: {dot_0_2:.6f}")
    assert not torch.isclose(
        torch.tensor(dot_0_1), torch.tensor(dot_0_2), atol=1e-4
    ), "different offsets gave same dot product"
    print("different offsets give different dot products OK\n")

    print("=" * 50)
    print("ALL TESTS PASSED")
    print("=" * 50)