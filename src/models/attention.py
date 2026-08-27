import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ScaledDotProductAttention(nn.Module):
    """
    Computes scaled dot-product attention: 
    softmax(Q @ K^T / sqrt(d_k)) @ V
    """
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        # We apply dropout to the attention weights as per the original paper.
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: Tensor of shape (Batch, Heads, SeqLen_Q, d_k)
            key: Tensor of shape (Batch, Heads, SeqLen_K, d_k)
            value: Tensor of shape (Batch, Heads, SeqLen_K, d_v)
            mask: Optional tensor to mask out specific connections.
                  Shape typically (Batch, 1, 1, SeqLen_K) or (Batch, 1, SeqLen_Q, SeqLen_K)
        Returns:
            output: Tensor of shape (Batch, Heads, SeqLen_Q, d_v)
            attn_weights: Tensor of shape (Batch, Heads, SeqLen_Q, SeqLen_K)
        """
        # 1. Get d_k from the last dimension of the query tensor
        d_k = query.size(-1)
        
        # 2. Compute Q @ K^T
        # We transpose the last two dimensions of key: SeqLen_K and d_k
        # scores shape: (Batch, Heads, SeqLen_Q, SeqLen_K)
        scores = torch.matmul(query, key.transpose(-2, -1))
        
        # 3. Scale by sqrt(d_k)
        scores = scores / math.sqrt(d_k)
        
        # 4. Apply mask (if provided)
        if mask is not None:
            # We assume a mask convention where 0 means "mask out" (ignore) and 1 means "keep".
            # We fill the ignored positions with a very large negative number (-1e9)
            # so that when passed through softmax, they become exactly 0.
            scores = scores.masked_fill(mask == 0, -1e9)
            
        # 5. Apply Softmax to get attention weights
        # We take softmax over the last dimension (SeqLen_K), so rows sum to 1.
        attn_weights = F.softmax(scores, dim=-1)
        
        # 6. Apply Dropout to the weights
        attn_weights = self.dropout(attn_weights)
        
        # 7. Multiply by V
        # output shape: (Batch, Heads, SeqLen_Q, d_v)
        output = torch.matmul(attn_weights, value)
        
        return output, attn_weights

class MultiHeadAttention(nn.Module):
    """
    Standard Multi-Head Attention (MHA).

    Splits d_model into num_heads heads of dimension d_head, performs
    scaled dot-product attention on each head in parallel, then
    concatenates and re-projects the results.
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, (
            f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        )

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads  # dimension of each head

        # The four projection matrices from the paper (W_q, W_k, W_v, W_o).
        # Note: each projects d_model -> d_model, NOT d_model -> d_head.
        # More on why below!
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        # Reuse our Step 2 module for the core attention computation.
        self.attention = ScaledDotProductAttention(dropout=dropout)

    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: (Batch, SeqLen_Q, d_model)
            key:   (Batch, SeqLen_K, d_model)
            value: (Batch, SeqLen_K, d_model)
            mask:  broadcastable to (Batch, 1, SeqLen_Q, SeqLen_K) or (Batch, 1, 1, SeqLen_K)

        Returns:
            output: (Batch, SeqLen_Q, d_model)
            attn_weights: (Batch, num_heads, SeqLen_Q, SeqLen_K)
        """
        batch_size = query.size(0)

        # ---- 1. Project Q, K, V (all heads at once, see concept check above) ----
        # Each is still (Batch, SeqLen, d_model) at this point.
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        # ---- 2. THE RESHAPE TRICK: split heads ----
        # (B, S, d_model) -> (B, S, num_heads, d_head) -> (B, num_heads, S, d_head)
        Q = Q.view(batch_size, -1, self.num_heads, self.d_head).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_head).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_head).transpose(1, 2)

        # ---- 3. Core attention (from Step 2) ----
        # Runs all heads in parallel: the num_heads dim acts like an extra batch dim.
        attn_output, attn_weights = self.attention(Q, K, V, mask=mask)
        # attn_output: (B, num_heads, SeqLen_Q, d_head)

        # ---- 4. Reverse the reshape: merge heads back together ----
        # (B, num_heads, S, d_head) -> (B, S, num_heads, d_head) -> (B, S, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)

        # ---- 5. Final output projection W_o ----
        output = self.W_o(attn_output)

        return output, attn_weights

class GroupedQueryAttention(nn.Module):
    """
    Grouped-Query Attention (GQA).

    Like MHA, but K and V use fewer heads (num_kv_heads). Each KV head is
    shared by (num_heads // num_kv_heads) query heads. When
    num_kv_heads == num_heads this is exactly MHA; when num_kv_heads == 1
    this is Multi-Query Attention (MQA).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert d_model % num_heads == 0, (
            f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        )
        assert num_heads % num_kv_heads == 0, (
            f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
        )

        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.d_head = d_model // num_heads
        self.num_queries_per_kv = num_heads // num_kv_heads  # group size

        # Q still projects to full d_model (all query heads).
        self.W_q = nn.Linear(d_model, d_model, bias=False)

        # K and V project to FEWER dimensions: only num_kv_heads * d_head.
        # This is the whole point of GQA — fewer KV parameters (and smaller KV cache).
        kv_dim = num_kv_heads * self.d_head
        self.W_k = nn.Linear(d_model, kv_dim, bias=False)
        self.W_v = nn.Linear(d_model, kv_dim, bias=False)

        # Output projection is still full d_model -> d_model.
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.attention = ScaledDotProductAttention(dropout=dropout)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        """
        Repeat KV heads so they align with Q heads.

        Input:  (B, num_kv_heads, S, d_head)
        Output: (B, num_heads,    S, d_head)

        Example: num_heads=8, num_kv_heads=2
                 each KV head is repeated 4 times -> 8 heads total.
        """
        if self.num_queries_per_kv == 1:
            return x  # already MHA-equivalent, nothing to do
        # repeat_interleave along the head dimension (dim=1)
        return x.repeat_interleave(self.num_queries_per_kv, dim=1)

    def forward(self, query, key, value, mask=None):
        """
        Args / Returns: same shapes as MultiHeadAttention.forward
            query: (B, SeqLen_Q, d_model)
            key:   (B, SeqLen_K, d_model)
            value: (B, SeqLen_K, d_model)
            mask:  broadcastable to (B, 1, SeqLen_Q, SeqLen_K)
        Returns:
            output:       (B, SeqLen_Q, d_model)
            attn_weights: (B, num_heads, SeqLen_Q, SeqLen_K)
        """
        batch_size = query.size(0)

        # ---- 1. Project ----
        Q = self.W_q(query)  # (B, S_q, d_model)
        K = self.W_k(key)    # (B, S_k, num_kv_heads * d_head)  <-- smaller!
        V = self.W_v(value)  # (B, S_k, num_kv_heads * d_head)

        # ---- 2. Split heads ----
        # Q: (B, S_q, d_model) -> (B, num_heads, S_q, d_head)
        Q = Q.view(batch_size, -1, self.num_heads, self.d_head).transpose(1, 2)

        # K/V: (B, S_k, num_kv_heads * d_head) -> (B, num_kv_heads, S_k, d_head)
        K = K.view(batch_size, -1, self.num_kv_heads, self.d_head).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_kv_heads, self.d_head).transpose(1, 2)

        # ---- 3. Expand KV heads to match Q heads ----
        K = self._repeat_kv(K)  # (B, num_heads, S_k, d_head)
        V = self._repeat_kv(V)

        # ---- 4. Core attention (identical to MHA from here) ----
        attn_output, attn_weights = self.attention(Q, K, V, mask=mask)

        # ---- 5. Merge heads + output projection ----
        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .view(batch_size, -1, self.d_model)
        )
        output = self.W_o(attn_output)

        return output, attn_weights
    