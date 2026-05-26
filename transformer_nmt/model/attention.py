from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import weight_norm

from transformer_nmt.model.utils import ApplyAttentionMask


class AttentionQKV(nn.Module):
    """Scaled dot-product attention.

    Y = softmax(mask(Q @ K^T) / sqrt(d_k)) @ V

    Supports both self-attention (one input sequence) and cross-attention
    (X_tgt is Q, X_src is K and V). d_v may differ from d_k; the output
    dimensionality equals d_v.
    """

    def __init__(self):
        super().__init__()
        self.apply_mask = ApplyAttentionMask()

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            queries: [..., n_queries, d_k]
            keys:    [..., n_keyval, d_k]
            values:  [..., n_keyval, d_v]
            mask:    [batch_size, n_queries, n_keyval]  (1=keep, 0=discard)

        Returns:
            output:       [..., n_queries, d_v]
            attn_weights: [..., n_queries, n_keyval]
        """
        key_dim = torch.tensor(keys.shape[-1], dtype=torch.float32)
        scores = torch.matmul(queries, keys.transpose(-2, -1)) / torch.sqrt(key_dim)
        if mask is not None:
            scores = self.apply_mask(scores, mask)
        attn_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, values)
        return output, attn_weights


class MultiHeadProjection(nn.Module):
    """Multi-head attention projection.

    Splits Q/K/V into h heads, applies AttentionQKV independently on each,
    then concatenates the per-head outputs.
    """

    def __init__(self, n_heads: int, feature_sizes: tuple[int, int]):
        """
        Args:
            n_heads: Number of attention heads.
            feature_sizes: (d_q, d_k) — both must be divisible by n_heads.
        """
        super().__init__()
        self.attention_map = AttentionQKV()
        self.n_heads = n_heads
        for size in feature_sizes:
            assert size % self.n_heads == 0, "Feature size must be divisible by n_heads"

    def forward(
        self,
        inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            inputs: (queries, keys, values)
                queries: [batch, n_queries, d_k]
                keys:    [batch, n_keyval,  d_k]
                values:  [batch, n_keyval,  d_v]
            mask: [batch, n_queries, n_keyval]

        Returns:
            output: [batch, n_queries, d_v]
        """
        queries, keys, values = inputs
        queries_split = self._split_heads(queries)
        keys_split = self._split_heads(keys)
        values_split = self._split_heads(values)
        attention_output_split, _ = self.attention_map(
            queries_split, keys_split, values_split, mask=mask
        )
        return self._combine_heads(attention_output_split)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        """[batch, n, d] → [batch, n_heads, n, d // n_heads]"""
        assert len(tensor.shape) == 3
        batch_size, seq_len, feature_size = tensor.shape
        head_size = feature_size // self.n_heads
        return tensor.reshape(batch_size, seq_len, self.n_heads, head_size).transpose(1, 2)

    def _combine_heads(self, tensor_split: torch.Tensor) -> torch.Tensor:
        """[batch, n_heads, n, d_h] → [batch, n, n_heads * d_h]"""
        assert len(tensor_split.shape) == 4
        batch_size, n_heads, seq_len, head_size = tensor_split.shape
        return tensor_split.transpose(1, 2).reshape(batch_size, seq_len, n_heads * head_size)


class MultiHeadAttention(nn.Module):
    """Multi-head self- or cross-attention (Vaswani et al., 2017).

    Projects Q, K, V with separate weight-normed linear layers, applies
    multi-head projection, then projects the concatenated output.
    """

    def __init__(self, n_heads: int, input_shapes: tuple[int, int]):
        """
        Args:
            n_heads: Number of attention heads.
            input_shapes: (qa_channels, ma_channels) — query-antecedent and
                memory-antecedent channel counts. Must be equal and divisible
                by n_heads.
        """
        super().__init__()
        self.qa_channels, self.ma_channels = input_shapes
        self.n_heads = n_heads
        self.attention_layer = MultiHeadProjection(n_heads, (self.qa_channels, self.ma_channels))

        assert self.qa_channels % self.n_heads == 0
        assert self.ma_channels % self.n_heads == 0
        assert self.qa_channels == self.ma_channels

        self.query_layer = weight_norm(nn.Linear(self.qa_channels, self.qa_channels, bias=False))
        self.key_layer = weight_norm(nn.Linear(self.qa_channels, self.qa_channels, bias=False))
        self.value_layer = weight_norm(nn.Linear(self.ma_channels, self.ma_channels, bias=False))
        self.output_layer = weight_norm(nn.Linear(self.qa_channels, self.qa_channels, bias=False))

        def weights_init(m):
            nn.init.xavier_uniform_(m.weight.data)

        self.query_layer.apply(weights_init)
        self.key_layer.apply(weights_init)
        self.value_layer.apply(weights_init)
        self.output_layer.apply(weights_init)

    def forward(
        self,
        inputs: tuple[torch.Tensor, torch.Tensor],
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            inputs: (query_antecedent, memory_antecedent)
                query_antecedent:  [batch, n_queries, qa_channels]
                memory_antecedent: [batch, n_keyval,  ma_channels]
            mask: [batch, n_queries, n_keyval]

        Returns:
            output: [batch, n_queries, qa_channels]
        """
        assert len(inputs) == 2
        query_antecedent, memory_antecedent = inputs
        q = self.query_layer(query_antecedent)
        k = self.key_layer(memory_antecedent)
        v = self.value_layer(memory_antecedent)
        attention_output = self.attention_layer((q, k, v), mask=mask)
        return self.output_layer(attention_output)
