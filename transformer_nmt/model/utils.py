from typing import Optional

import torch
from torch import nn


def get_model_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


class EmbeddingTranspose(nn.Module):
    """Projects decoder hidden states to vocabulary logits by multiplying
    against the transpose of the token embedding table.
    Reuses the embedding weights, reducing the total parameter count.
    """

    def __init__(self, embedding_layer: nn.Embedding):
        super().__init__()
        self.embedding = embedding_layer

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: [batch, tgt_len, d_model]

        Returns:
            pred_logits: [batch, tgt_len, vocab_size]
        """
        embed_mat = self.embedding.weight.detach()
        return torch.matmul(inputs, embed_mat.T)


class ApplyAttentionMask(nn.Module):
    """Adds a large negative bias to masked positions before softmax.

    Mask convention: 1 = valid, 0 = invalid.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        similarity: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            similarity: [batch, (heads,) q_len, k_len]
            mask:       [batch, q_len, k_len]

        Returns:
            masked_similarity: same shape as similarity.
        """
        if mask is None:
            return similarity
        assert len(similarity.shape) in (3, 4)
        assert len(mask.shape) == 3
        if len(mask.shape) != len(similarity.shape):
            assert similarity[:, 0].shape == mask.shape
            mask = mask.unsqueeze(dim=1)
        else:
            assert similarity.shape == mask.shape
        bias = -1e9 * torch.logical_not(mask).float()
        return similarity + bias


def convert_padding_mask_to_attention_mask(
    sequence: torch.Tensor,
    padding_mask: torch.Tensor,
) -> torch.Tensor:
    """Broadcast a 2-D padding mask to a 3-D attention mask.

    Args:
        sequence:     [batch, seq_len_1, d]
        padding_mask: [batch, seq_len_2]  (1=valid, 0=pad)

    Returns:
        attention_mask: [batch, seq_len_1, seq_len_2]
    """
    assert padding_mask.shape[0] == sequence.shape[0]
    assert len(padding_mask.shape) == 2
    return padding_mask[:, None, :].repeat(1, sequence.shape[1], 1)


def convert_sequence_length_to_sequence_mask(
    sequence: torch.Tensor,
    sequence_lengths: torch.Tensor,
) -> torch.Tensor:
    """Convert per-sample sequence lengths to a boolean padding mask.

    Args:
        sequence:         [batch, seq_len, d]
        sequence_lengths: [batch]

    Returns:
        mask: [batch, seq_len]  (True where position < length)
    """
    assert sequence_lengths.shape[0] == sequence.shape[0]
    assert len(sequence_lengths.shape) == 1
    indices = torch.arange(sequence.shape[1])[None, :].repeat(sequence_lengths.shape[0], 1)
    return indices < sequence_lengths[:, None]


def convert_to_attention_mask(
    sequence: torch.Tensor,
    mask: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Normalize any mask shape to a 3-D boolean attention mask.

    Args:
        sequence: [batch, seq_len]
        mask: None, or [batch], or [batch, seq_len], or [batch, seq_len, seq_len]

    Returns:
        Optional[torch.Tensor]: [batch, seq_len, seq_len] boolean mask, or None.
    """
    if mask is None:
        return None
    if len(mask.shape) == 1:
        mask = convert_sequence_length_to_sequence_mask(sequence, mask)
    if len(mask.shape) == 2:
        mask = convert_padding_mask_to_attention_mask(sequence, mask)
    if mask.dtype != torch.bool:
        mask = mask.bool()
    return mask
