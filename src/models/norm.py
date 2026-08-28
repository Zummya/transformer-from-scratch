import torch
import torch.nn as nn


# Normalization modules for the Transformer.
#
# Two normalization schemes are implemented:
#   LayerNorm  : used in configurations C1, C2, C3, C5
#   RMSNorm    : used in configuration C4
#
# Both are applied in Pre-Norm style inside each transformer layer:
#   x = x + Sublayer(Norm(x))
# rather than Post-Norm:
#   x = Norm(x + Sublayer(x))
#
# Pre-Norm is more training stable in deep networks because gradients
# flow directly through the residual stream without passing through
# the normalization operation.


class LayerNorm(nn.Module):
    """
    Layer Normalization (Ba et al., 2016).

    Normalizes across the feature dimension (d_model), then applies
    learnable per-feature scale (gamma) and shift (beta).

    Unlike BatchNorm which normalizes across the batch dimension,
    LayerNorm normalizes each token's feature vector independently,
    making it suitable for variable length sequences.
    """
class LayerNorm(nn.Module):
    """
    Layer Normalization (Ba et al., 2016).

    Normalizes across the feature dimension (d_model), then applies
    learnable per-feature scale (gamma) and shift (beta).

    Unlike BatchNorm which normalizes across the batch dimension,
    LayerNorm normalizes each token's feature vector independently,
    making it suitable for variable length sequences.
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        """
        Args:
            d_model: feature dimension to normalize over
            eps:     small constant added to denominator for numerical
                     stability, prevents division by zero when variance is 0
        """
        super().__init__()
        self.eps = eps

        # Learnable scale and shift, one value per feature dimension.
        # Initialized to gamma=1, beta=0 so the initial transformation
        # is the identity (normalized output is unchanged at init).
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta  = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply layer normalization to the last dimension.

        Args:
            x: any shape ending in d_model, typically (Batch, SeqLen, d_model)

        Returns:
            Tensor of same shape, normalized across the last dimension.
        """
        # Compute mean over last dim, keep dims for broadcasting.
        # mean shape: (Batch, SeqLen, 1)
        mean = x.mean(dim=-1, keepdim=True)

        # Compute variance over last dim.
        # We use the biased estimator (unbiased=False) to match nn.LayerNorm.
        # var shape: (Batch, SeqLen, 1)
        var = x.var(dim=-1, keepdim=True, unbiased=False)

        # Normalize: zero mean, unit variance across d_model.
        # (x - mean) and sqrt(var + eps) both broadcast over d_model dim.
        x_norm = (x - mean) / torch.sqrt(var + self.eps)

        # Apply learnable scale and shift.
        # gamma and beta are (d_model,), broadcast over (Batch, SeqLen).
        return self.gamma * x_norm + self.beta


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (Zhang & Sennrich, 2019).

    A simpler alternative to LayerNorm that drops the mean-centering
    (re-centering) step and only performs re-scaling via the RMS.
    Empirically matches LayerNorm quality with fewer operations.

    Used in LLaMA, Mistral, and our C4 configuration.
    No shift parameter (beta) -- only a scale parameter (gamma).
    """
class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (Zhang & Sennrich, 2019).

    A simpler alternative to LayerNorm that drops the mean-centering
    (re-centering) step and only performs re-scaling via the RMS.
    Empirically matches LayerNorm quality with fewer operations.

    Used in LLaMA, Mistral, and our C4 configuration.
    No shift parameter (beta) -- only a scale parameter (gamma).
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        """
        Args:
            d_model: feature dimension to normalize over
            eps:     small constant for numerical stability
        """
        super().__init__()
        self.eps = eps

        # Only a scale parameter, no shift.
        # RMSNorm hypothesis: re-centering (beta) is unnecessary,
        # re-scaling (gamma) is sufficient for training stability.
        self.gamma = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply RMS normalization to the last dimension.

        Args:
            x: any shape ending in d_model, typically (Batch, SeqLen, d_model)

        Returns:
            Tensor of same shape, RMS-normalized across the last dimension.
        """
        # Compute RMS over the last dimension.
        # mean(x^2): average of squared values, shape (Batch, SeqLen, 1)
        # Adding eps before sqrt for numerical stability.
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

        # Normalize by RMS, then apply learnable scale.
        # Note: no mean subtraction, no beta shift.
        return self.gamma * (x / rms)
    
if __name__ == "__main__":
    torch.manual_seed(0)

    # ================================================================
    # LAYERNORM TESTS
    # ================================================================
    print("=" * 50)
    print("LAYERNORM TESTS")
    print("=" * 50 + "\n")

    B, S, d_model = 2, 10, 512

    ln = LayerNorm(d_model=d_model)
    x  = torch.randn(B, S, d_model)

    # Test 1 basic shape check
    out = ln(x)
    print("=== LayerNorm, basic shapes ===")
    print(f"input:  {tuple(x.shape)}")
    print(f"output: {tuple(out.shape)}")
    assert out.shape == (B, S, d_model)
    print("shapes OK\n")

    # Test 2 learnable parameter count
    # Expect gamma (d_model,) + beta (d_model,) = 2 * d_model
    num_params = sum(p.numel() for p in ln.parameters())
    print("=== LayerNorm, parameter count ===")
    print(f"d_model: {d_model}")
    print(f"expected parameters: {2 * d_model}")
    print(f"actual parameters:   {num_params}")
    assert num_params == 2 * d_model
    print("parameter count OK\n")

    # Test 3 zero mean and unit variance after normalization
    # With gamma=1 and beta=0 (default init), the output should have
    # mean ~ 0 and std ~ 1 across the last dimension for each token.
    print("=== LayerNorm, zero mean and unit variance ===")
    out_mean = out.mean(dim=-1)
    out_std  = out.std(dim=-1, unbiased=False)
    print(f"mean of output (expect ~0): {out_mean.abs().max().item():.6f}")
    print(f"std  of output (expect ~1): {out_std.mean().item():.6f}")
    assert torch.allclose(out_mean, torch.zeros(B, S), atol=1e-5), (
        "LayerNorm output mean is not zero"
    )
    assert torch.allclose(out_std, torch.ones(B, S), atol=1e-5), (
        "LayerNorm output std is not one"
    )
    print("zero mean and unit variance OK\n")

    # Test 4 equivalence with nn.LayerNorm
    # Our implementation should produce identical results to PyTorchs
    # built in LayerNorm for the same weights and input.
    print("=== LayerNorm, equivalence with nn.LayerNorm ===")
    torch_ln = nn.LayerNorm(d_model, eps=1e-6)

    # Copy our learned weights into the torch module
    with torch.no_grad():
        torch_ln.weight.copy_(ln.gamma)
        torch_ln.bias.copy_(ln.beta)

    out_ours  = ln(x)
    out_torch = torch_ln(x)
    print(f"max absolute difference: {(out_ours - out_torch).abs().max().item():.8f}")
    assert torch.allclose(out_ours, out_torch, atol=1e-6), (
        "our LayerNorm differs from nn.LayerNorm"
    )
    print("equivalence with nn.LayerNorm OK\n")

    # Test 5 gamma and beta actually do something
    # If we set gamma=2 and beta=1, the output should be 2 * normalized + 1
    print("=== LayerNorm, gamma and beta have effect ===")
    ln_custom = LayerNorm(d_model=d_model)
    with torch.no_grad():
        ln_custom.gamma.fill_(2.0)
        ln_custom.beta.fill_(1.0)

    out_default = ln(x)           # gamma=1, beta=0
    out_custom  = ln_custom(x)    # gamma=2, beta=1

    expected = 2.0 * out_default + 1.0
    print(f"max absolute difference from expected: {(out_custom - expected).abs().max().item():.8f}")
    assert torch.allclose(out_custom, expected, atol=1e-5), (
        "gamma and beta are not applied correctly"
    )
    print("gamma and beta effect OK\n")

    # ================================================================
    # RMSNORM TESTS
    # ================================================================
    print("=" * 50)
    print("RMSNORM TESTS")
    print("=" * 50 + "\n")

    rms = RMSNorm(d_model=d_model)
    out_rms = rms(x)

    # Test 6 basic shape check
    print("=== RMSNorm, basic shapes ===")
    print(f"input:  {tuple(x.shape)}")
    print(f"output: {tuple(out_rms.shape)}")
    assert out_rms.shape == (B, S, d_model)
    print("shapes OK\n")

    # Test 7 learnable parameter count
    # Expect only gamma (d_model,), no beta
    num_params_rms = sum(p.numel() for p in rms.parameters())
    print("=== RMSNorm, parameter count ===")
    print(f"d_model: {d_model}")
    print(f"expected parameters: {d_model}")
    print(f"actual parameters:   {num_params_rms}")
    assert num_params_rms == d_model
    assert num_params_rms == num_params // 2, (
        "RMSNorm should have half the parameters of LayerNorm"
    )
    print("parameter count OK\n")

    # Test 8 manual RMS check
    # Verify the RMS computation matches what we compute by hand
    # on a small controlled example.
    print("=== RMSNorm, manual RMS check ===")
    x_small   = torch.tensor([[[3.0, 4.0]]])   # shape (1, 1, 2)
    rms_small = RMSNorm(d_model=2, eps=0.0)    # eps=0 for exact arithmetic

    with torch.no_grad():
        rms_small.gamma.fill_(1.0)

    out_small = rms_small(x_small)

    # RMS of [3, 4] = sqrt((9 + 16) / 2) = sqrt(12.5) = 3.5355...
    # normalized:  [3/3.5355, 4/3.5355] = [0.8485, 1.1314]
    expected_rms   = (3.0**2 + 4.0**2) / 2
    expected_rms   = expected_rms ** 0.5
    expected_out   = torch.tensor([[[3.0 / expected_rms, 4.0 / expected_rms]]])

    print(f"input:    {x_small.tolist()}")
    print(f"expected: {expected_out.tolist()}")
    print(f"got:      {out_small.tolist()}")
    print(f"RMS of [3,4]: {expected_rms:.6f}")
    assert torch.allclose(out_small, expected_out, atol=1e-5), (
        "RMSNorm manual computation does not match"
    )
    print("manual RMS check OK\n")

    # Test 9 RMSNorm is NOT the same as LayerNorm
    # They should produce different outputs for the same input,
    # proving the mean subtraction step in LayerNorm matters.
    print("=== RMSNorm vs LayerNorm, outputs differ ===")
    out_ln  = ln(x)
    out_rms = rms(x)
    are_same = torch.allclose(out_ln, out_rms, atol=1e-4)
    print(f"outputs are identical: {are_same}  (expect False)")
    assert not are_same, (
        "RMSNorm and LayerNorm produced identical outputs, something is wrong"
    )
    print("outputs correctly differ OK\n")

    # Test 10 RMSNorm with non-zero mean input shows the difference clearly
    # If x has a large mean shift, LayerNorm removes it but RMSNorm does not.
    # This makes the behavioral difference between them concrete.
    print("=== RMSNorm vs LayerNorm, mean shift sensitivity ===")
    x_shifted = x + 100.0    # large constant shift, mean is now ~100

    out_ln_shifted  = ln(x_shifted)
    out_rms_shifted = rms(x_shifted)

    # LayerNorm subtracts the mean so its output should be nearly identical
    # to its output on x (the shift is removed entirely).
    ln_sensitivity  = (out_ln_shifted  - out_ln).abs().max().item()

    # RMSNorm does not subtract the mean so a large shift changes its output
    # significantly compared to the unshifted input.
    rms_sensitivity = (out_rms_shifted - out_rms).abs().max().item()

    print(f"LayerNorm max change after +100 shift:  {ln_sensitivity:.6f}  (expect ~0)")
    print(f"RMSNorm  max change after +100 shift:   {rms_sensitivity:.6f}  (expect large)")
    assert ln_sensitivity < 1e-4, (
        "LayerNorm should be invariant to constant input shifts"
    )
    assert rms_sensitivity > 1.0, (
        "RMSNorm should be sensitive to constant input shifts"
    )
    print("mean shift sensitivity OK\n")

    print("=" * 50)
    print("ALL TESTS PASSED")
    print("=" * 50)