from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

import transformer_nmt.model.utils as model_utils
from transformer_nmt.model.utils import EmbeddingTranspose
from transformer_nmt.model.attention import MultiHeadAttention


class PositionEmbedding(nn.Module):
    """Sinusoidal positional encoding (Vaswani et al., 2017, §3.5).

    Adds position-dependent sin/cos signals to token embeddings so the model
    can reason about sequence order.
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        assert hidden_size % 2 == 0, "hidden_size must be even for sinusoidal encoding"
        power = torch.arange(0, hidden_size, step=2, dtype=torch.float32) / hidden_size
        self.divisor = 10000 ** power
        self.hidden_size = hidden_size

    def forward(self, inputs: torch.Tensor, start: int = 1) -> torch.Tensor:
        """
        Args:
            inputs: [batch, seq_len, hidden_size]
            start:  starting position index (1-based)

        Returns:
            embedding: [batch, seq_len, hidden_size]
        """
        assert inputs.shape[-1] == self.hidden_size
        sequence_length = inputs.shape[1]
        seq_pos = torch.arange(start, sequence_length + start, dtype=torch.float32)
        index = seq_pos[None, :, None].repeat(1, 1, self.hidden_size // 2)
        sin_embedding = torch.sin(index / self.divisor)
        cos_embedding = torch.cos(index / self.divisor)
        position_embedding = torch.stack((sin_embedding, cos_embedding), dim=3).view(
            1, sequence_length, self.hidden_size
        )
        return inputs + position_embedding.to(inputs.device)


class TransformerFeedForward(nn.Module):
    """Position-wise feed-forward network with pre-LayerNorm and residual.

    x → LayerNorm → Linear → ReLU → Linear → Dropout → (+x)
    """

    def __init__(
        self,
        input_size: int,
        filter_size: int,
        hidden_size: int,
        dropout: Optional[float],
    ):
        """
        Args:
            input_size:  Input (and output) dimensionality.
            filter_size: Hidden dimensionality of the MLP.
            hidden_size: Output dimensionality; must equal input_size.
            dropout:     Dropout probability. None disables dropout.
        """
        super().__init__()
        assert input_size == hidden_size
        self.norm = nn.LayerNorm(input_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(input_size, filter_size),
            nn.ReLU(),
            nn.Linear(filter_size, hidden_size),
        )

        def weights_init(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight.data)

        self.feed_forward.apply(weights_init)
        self.dropout = nn.Dropout(0 if dropout is None else dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        out = self.norm(inputs)
        out = self.feed_forward(out)
        out = self.dropout(out)
        return inputs + out


class TransformerEncoderBlock(nn.Module):
    """Single encoder block: pre-LayerNorm self-attention + FFN.

    x → LayerNorm → MultiHeadSelfAttention → (+x) → FFN
    """

    def __init__(
        self,
        input_size: int,
        n_heads: int,
        filter_size: int,
        hidden_size: int,
        dropout: Optional[float] = None,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(input_size)
        self.self_attention = MultiHeadAttention(n_heads, [input_size, input_size])
        self.feed_forward = TransformerFeedForward(input_size, filter_size, hidden_size, dropout)

    def forward(
        self,
        inputs: torch.Tensor,
        self_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            inputs:              [batch, n, d]
            self_attention_mask: [batch, n, n]  (optional)

        Returns:
            output: [batch, n, d]
        """
        normed = self.norm(inputs)
        attn_out = self.self_attention((normed, normed), mask=self_attention_mask)
        residual = inputs + attn_out
        return self.feed_forward(residual)


class TransformerDecoderBlock(nn.Module):
    """Single decoder block: masked self-attention + cross-attention + FFN.

    encoder_outputs → LayerNormA ─────────────────────────────────────────
                                                                          |
    decoder_inputs  → LayerNormB → MHSelfAttn ──→ LayerNormC → MHCrossAttn → FFN → out
         |                                   |  |                          |
         ─────────────────────────────────────  ───────────────────────────
    """

    def __init__(
        self,
        input_size: int,
        n_heads: int,
        filter_size: int,
        hidden_size: int,
        dropout: Optional[float] = None,
    ):
        super().__init__()
        self.self_norm = nn.LayerNorm(input_size)
        self.self_attention = MultiHeadAttention(n_heads, [input_size, input_size])
        self.cross_attention = MultiHeadAttention(n_heads, [input_size, input_size])
        self.cross_norm_source = nn.LayerNorm(input_size)
        self.cross_norm_target = nn.LayerNorm(input_size)
        self.feed_forward = TransformerFeedForward(input_size, filter_size, hidden_size, dropout)

    def forward(
        self,
        decoder_inputs: torch.Tensor,
        encoder_outputs: torch.Tensor,
        self_attention_mask: Optional[torch.Tensor] = None,
        cross_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            decoder_inputs:      [batch, n_tgt, d]
            encoder_outputs:     [batch, n_src, d]
            self_attention_mask: [batch, n_tgt, n_tgt]
            cross_attention_mask:[batch, n_tgt, n_src]

        Returns:
            output: [batch, n_tgt, d]
        """
        self_normed = self.self_norm(decoder_inputs)
        self_attn_out = self.self_attention((self_normed, self_normed), mask=self_attention_mask)
        self_residual = decoder_inputs + self_attn_out

        encoder_normed = self.cross_norm_source(encoder_outputs)
        target_normed = self.cross_norm_target(self_residual)
        cross_attn_out = self.cross_attention((target_normed, encoder_normed), mask=cross_attention_mask)
        cross_residual = self_residual + cross_attn_out
        return self.feed_forward(cross_residual)


class TransformerEncoder(nn.Module):
    """Stack of TransformerEncoderBlocks."""

    def __init__(
        self,
        embedding_layer: "TransformerInputEmbedding",
        n_layers: int,
        n_heads: int,
        d_model: int,
        d_filter: int,
        dropout: Optional[float] = None,
    ):
        super().__init__()
        self.embedding_layer = embedding_layer
        embed_size = self.embedding_layer.embed_size
        self.encoding_stack = []
        for i in range(n_layers):
            encoder = TransformerEncoderBlock(embed_size, n_heads, d_filter, d_model, dropout)
            setattr(self, f"encoder{i}", encoder)
            self.encoding_stack.append(encoder)

    def forward(
        self,
        inputs: torch.Tensor,
        encoder_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            inputs:       [batch, src_len]  token ids
            encoder_mask: [batch, src_len, src_len]

        Returns:
            output: [batch, src_len, d_model]
        """
        output = self.embedding_layer(inputs)
        for encoder in self.encoding_stack:
            output = encoder(output, self_attention_mask=encoder_mask)
        return output


class TransformerDecoder(nn.Module):
    """Stack of TransformerDecoderBlocks followed by a vocabulary projection."""

    def __init__(
        self,
        embedding_layer: "TransformerInputEmbedding",
        output_layer: EmbeddingTranspose,
        n_layers: int,
        n_heads: int,
        d_model: int,
        d_filter: int,
        dropout: float = 0,
        pad_token_id: int = 0,
    ):
        super().__init__()
        self.embedding_layer = embedding_layer
        embed_size = self.embedding_layer.embed_size
        self.decoding_stack = []
        for i in range(n_layers):
            decoder = TransformerDecoderBlock(embed_size, n_heads, d_filter, d_model, dropout)
            setattr(self, f"decoder{i}", decoder)
            self.decoding_stack.append(decoder)
        self.output_layer = output_layer
        self.pad_token_id = pad_token_id

    def forward(
        self,
        target_input: torch.Tensor,
        encoder_output: torch.Tensor,
        encoder_mask: Optional[torch.Tensor] = None,
        decoder_mask: Optional[torch.Tensor] = None,
        mask_future: bool = False,
        shift_target_sequence_right: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            target_input:                [batch, tgt_len]
            encoder_output:              [batch, src_len, d_model]
            encoder_mask:                [batch, src_len, src_len]
            decoder_mask:                [batch, tgt_len, tgt_len]
            mask_future:                 If True, apply causal mask.
            shift_target_sequence_right: If True, right-shift target by one position.

        Returns:
            pred_logits: [batch, tgt_len, vocab_size]
        """
        if shift_target_sequence_right:
            target_input = self.shift_target_sequence_right(target_input)

        target_embedding = self.embedding_layer(target_input)
        batch_size = target_embedding.shape[0]
        sequence_length = target_embedding.shape[1]
        self_attention_mask = self.get_self_attention_mask(
            batch_size, sequence_length, decoder_mask, mask_future, device=target_input.device
        )
        cross_attention_mask = self.get_cross_attention_mask(
            encoder_output, target_input, encoder_mask, decoder_mask
        )
        decoder_output = target_embedding
        for decoder in self.decoding_stack:
            decoder_output = decoder(
                decoder_output,
                encoder_outputs=encoder_output,
                self_attention_mask=self_attention_mask,
                cross_attention_mask=cross_attention_mask,
            )
        return self.output_layer(decoder_output)

    def shift_target_sequence_right(self, target_sequence: torch.Tensor) -> torch.Tensor:
        constant_values = (
            self.pad_token_id
            if target_sequence.dtype in [torch.int32, torch.int64]
            else 1e-10
        )
        target_sequence = F.pad(target_sequence, [1, 0, 0, 0], value=constant_values)[:, :-1]
        return target_sequence

    def get_future_mask(
        self,
        batch_size: int,
        sequence_length: int,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        xind = torch.arange(sequence_length)[None, :].repeat(sequence_length, 1)
        yind = torch.arange(sequence_length)[:, None].repeat(1, sequence_length)
        mask = (yind >= xind)[None, ...].repeat(batch_size, 1, 1)
        return mask.to(device=device) if device is not None else mask

    def get_self_attention_mask(
        self,
        batch_size: int,
        sequence_length: int,
        decoder_mask: torch.Tensor,
        mask_future: bool,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        if not mask_future:
            return decoder_mask
        elif decoder_mask is None:
            return self.get_future_mask(batch_size, sequence_length, device=device)
        else:
            return decoder_mask & self.get_future_mask(batch_size, sequence_length, device=device)

    def get_cross_attention_mask(
        self,
        encoder_output: torch.Tensor,
        decoder_input: torch.Tensor,
        encoder_mask: torch.Tensor,
        decoder_mask: torch.Tensor,
    ) -> torch.Tensor:
        if encoder_mask is None and decoder_mask is None:
            return None
        elif encoder_mask is None:
            return (
                decoder_mask[:, 0, :][:, None, :]
                .repeat(1, encoder_output.shape[1], 1)
                .permute(0, 2, 1)
            )
        elif decoder_mask is None:
            return (
                encoder_mask[:, 0, :][:, :, None]
                .repeat(1, 1, decoder_input.shape[1])
                .permute(0, 2, 1)
            )
        else:
            dec_attn = (
                decoder_mask[:, 0, :][:, None, :]
                .repeat(1, encoder_output.shape[1], 1)
                .permute(0, 2, 1)
            )
            enc_attn = (
                encoder_mask[:, 0, :][:, :, None]
                .repeat(1, 1, decoder_input.shape[1])
                .permute(0, 2, 1)
            )
            return torch.logical_and(enc_attn, dec_attn)


class TransformerInputEmbedding(nn.Module):
    """Token embedding table with positional encoding and dropout."""

    def __init__(
        self,
        embed_size: int,
        vocab_size: int,
        dropout: Optional[float] = None,
        batch_norm: bool = False,
    ):
        super().__init__()
        self.embed_size = embed_size
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.position_encoding = PositionEmbedding(embed_size)
        self.dropout = nn.Dropout(0 if dropout is None else dropout)
        self.batch_norm = None if not batch_norm else nn.BatchNorm1d(embed_size)

    def forward(self, inputs: torch.Tensor, start: int = 1) -> torch.Tensor:
        """
        Args:
            inputs: [batch, n]  token ids
            start:  starting position index (default 1)

        Returns:
            embedding: [batch, n, embed_size]
        """
        embedding = self.dropout(self.embedding(inputs))
        if self.batch_norm:
            embedding = self.batch_norm(embedding.permute(0, 2, 1)).permute(0, 2, 1)
        return self.position_encoding(embedding, start=start)


class Transformer(nn.Module):
    """Encoder-decoder transformer for sequence-to-sequence tasks.

    The encoder and decoder share a single token embedding table. The decoder
    output projection also reuses that table (weight tying).

    Reference: Vaswani et al. "Attention Is All You Need" (2017).
    """

    def __init__(
        self,
        vocab_size: int,
        n_layers: int = 6,
        n_heads: int = 8,
        d_model: int = 512,
        d_filter: int = 2048,
        dropout: Optional[float] = None,
        **kwargs,
    ):
        """
        Args:
            vocab_size: Vocabulary size (shared src/tgt).
            n_layers:   Number of encoder and decoder layers each.
            n_heads:    Number of attention heads.
            d_model:    Token embedding dimensionality.
            d_filter:   FFN hidden dimensionality.
            dropout:    Dropout probability (None = disabled).
        """
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_model = d_model
        self.d_filter = d_filter
        self.dropout_weight = 0 if dropout is None else dropout

        input_embedding = TransformerInputEmbedding(d_model, vocab_size, dropout)
        output_layer = EmbeddingTranspose(input_embedding.embedding)

        self.encoder = TransformerEncoder(input_embedding, n_layers, n_heads, d_model, d_filter, dropout)
        self.decoder = TransformerDecoder(input_embedding, output_layer, n_layers, n_heads, d_model, d_filter, dropout)

    def forward(
        self,
        source_sequence: torch.Tensor,
        target_sequence: torch.Tensor,
        encoder_mask: torch.Tensor,
        decoder_mask: torch.Tensor,
        mask_future: bool = True,
        shift_target_sequence_right: bool = True,
    ) -> torch.Tensor:
        """
        Args:
            source_sequence: [batch, src_len]  token ids
            target_sequence: [batch, tgt_len]  token ids
            encoder_mask:    [batch, src_len]   padding mask (1=valid, 0=pad)
            decoder_mask:    [batch, tgt_len]   padding mask (1=valid, 0=pad)
            mask_future:                 Apply causal mask in decoder.
            shift_target_sequence_right: Right-shift target by one (teacher forcing).

        Returns:
            pred_logits: [batch, tgt_len, vocab_size]
        """
        encoder_attn_mask = model_utils.convert_to_attention_mask(source_sequence, encoder_mask)
        decoder_attn_mask = model_utils.convert_to_attention_mask(target_sequence, decoder_mask)
        encoder_output = self.encoder(source_sequence, encoder_mask=encoder_attn_mask)
        return self.decoder(
            target_sequence,
            encoder_output,
            encoder_mask=encoder_attn_mask,
            decoder_mask=decoder_attn_mask,
            mask_future=mask_future,
            shift_target_sequence_right=shift_target_sequence_right,
        )
