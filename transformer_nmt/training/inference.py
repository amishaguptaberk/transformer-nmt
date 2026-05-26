from typing import Optional

import torch
from torchmetrics.text import SacreBLEUScore

from transformer_nmt.data.tokenizer import TokenizerMetadata
from transformer_nmt.model.utils import get_model_device


def predict_translation_single(
    model: torch.nn.Module,
    source_sequence_single: torch.Tensor,
    source_padding_mask_single: torch.Tensor,
    pad_token_id: int,
    eos_token_id: int,
    max_output_len: Optional[int] = None,
) -> torch.Tensor:
    """Autoregressive greedy decoding for a single input sequence.

    Simpler but significantly slower than predict_translations(); useful mainly
    for illustration of how autoregressive inference works.

    Args:
        model:                        Transformer model.
        source_sequence_single:       [n_src]  source token ids.
        source_padding_mask_single:   [n_src]  source padding mask.
        pad_token_id:                 Pad token id.
        eos_token_id:                 EOS token id; stops decoding.
        max_output_len:               Maximum output length.

    Returns:
        torch.Tensor: [n_tgt] int64 token ids.
    """
    decoded_so_far: list[int] = [pad_token_id]
    ind_cur = 1
    device = get_model_device(model)
    source_sequence_single = source_sequence_single.to(device=device)
    source_padding_mask_single = source_padding_mask_single.to(device=device)

    while True:
        if (max_output_len is not None) and (ind_cur >= max_output_len):
            break
        decoder_input = torch.tensor([decoded_so_far], dtype=torch.int64, device=device)
        decoder_mask = (decoder_input != pad_token_id)
        decoder_mask[:, 0] = True
        with torch.no_grad():
            outputs = model(
                source_sequence=source_sequence_single.unsqueeze(0),
                target_sequence=decoder_input,
                encoder_mask=source_padding_mask_single.unsqueeze(0),
                decoder_mask=decoder_mask,
                mask_future=True,
                shift_target_sequence_right=False,
            )
            cur_pred_token_id = outputs.cpu().detach().argmax(dim=2)[0, ind_cur]
            decoded_so_far.append(cur_pred_token_id)
            if cur_pred_token_id == eos_token_id:
                break
        ind_cur += 1

    return torch.tensor(decoded_so_far, dtype=torch.int64)


def predict_translations(
    model: torch.nn.Module,
    source_sequence: torch.Tensor,
    source_padding_mask: torch.Tensor,
    pad_token_id: int,
    eos_token_id: int,
    max_output_len: int = 64,
) -> torch.Tensor:
    """Batched autoregressive greedy decoding.

    Args:
        model:                Transformer model.
        source_sequence:      [batch, n_src]  source token ids.
        source_padding_mask:  [batch, n_src]  source padding mask.
        pad_token_id:         Pad token id.
        eos_token_id:         EOS token id; decoding stops when all sequences emit EOS.
        max_output_len:       Maximum output sequence length.

    Returns:
        torch.Tensor: [batch, n_tgt] int64 token ids.
    """
    model.eval()
    batch_size = source_sequence.shape[0]
    device = get_model_device(model)
    source_sequence = source_sequence.to(device)
    source_padding_mask = source_padding_mask.to(device)

    target_sequence_tokens = torch.full((batch_size, 1), pad_token_id, dtype=torch.int64, device=device)
    finished_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
    max_additional_tokens = max(0, max_output_len - target_sequence_tokens.shape[1])

    for _ in range(max_additional_tokens):
        if finished_mask.all():
            break
        decoder_mask = (target_sequence_tokens != pad_token_id)
        decoder_mask[:, 0] = True
        with torch.no_grad():
            outputs = model(
                source_sequence=source_sequence,
                target_sequence=target_sequence_tokens,
                encoder_mask=source_padding_mask,
                decoder_mask=decoder_mask,
                mask_future=True,
                shift_target_sequence_right=False,
            )
        next_tokens = outputs[:, -1, :].argmax(dim=-1)
        next_tokens = torch.where(finished_mask, pad_token_id, next_tokens)
        target_sequence_tokens = torch.cat([target_sequence_tokens, next_tokens.unsqueeze(1)], dim=-1)
        finished_mask = finished_mask | (next_tokens == eos_token_id)

    return target_sequence_tokens


def visualize_predictions_translation(
    model: torch.nn.Module,
    tokenizer,
    tokenizer_meta: TokenizerMetadata,
    dataloader: torch.utils.data.DataLoader,
    num_samples: int = 5,
    max_output_len: int = 64,
    use_gen_batch_infer: bool = False,
    verbose: bool = False,
):
    """Print model translations for the first num_samples examples.

    Args:
        model:               Transformer model.
        tokenizer:           HuggingFace tokenizer.
        tokenizer_meta:      TokenizerMetadata.
        dataloader:          DataLoader to sample from.
        num_samples:         Number of examples to print.
        max_output_len:      Maximum output sequence length.
        use_gen_batch_infer: If True, use batched inference; otherwise single-item.
        verbose:             If True, also print token ids.
    """
    model.eval()
    device = get_model_device(model)
    sacre_bleu = SacreBLEUScore(lowercase=tokenizer_meta.strip_case, n_gram=4)
    num_samples_seen = 0

    for ind_batch, batch in enumerate(dataloader):
        source_sequence = batch["input_ids"].to(device=device)
        attention_mask = batch["attention_mask"].to(device=device)
        labels = batch["labels"]
        labels_text = tokenizer.decode(labels, skip_special_tokens=True)
        batchsize = source_sequence.shape[0]

        if not use_gen_batch_infer:
            for ind_batch_sample in range(batchsize):
                if num_samples_seen >= num_samples:
                    return
                decoded_out_single = predict_translation_single(
                    model=model,
                    source_sequence_single=source_sequence[ind_batch_sample, :],
                    source_padding_mask_single=attention_mask[ind_batch_sample, :],
                    pad_token_id=tokenizer_meta.pad_token_id,
                    eos_token_id=tokenizer_meta.eos_token_id,
                    max_output_len=max_output_len,
                )
                input_text = tokenizer.decode(source_sequence[ind_batch_sample], skip_special_tokens=True)
                decoded_text = tokenizer.decode(decoded_out_single, skip_special_tokens=True)
                true_target_text = labels_text[ind_batch_sample]
                sacre_bleu_score = sacre_bleu([decoded_text], [[true_target_text]])
                if verbose:
                    print(f"\n[batch={ind_batch} sample={num_samples_seen}]")
                print(f"Input:  {input_text}")
                print(f"Output: {decoded_text}")
                print(f"GT:     {true_target_text}")
                print(f"  SacreBLEU={sacre_bleu_score:.4f}")
                if verbose:
                    print(f"  input_ids={source_sequence[ind_batch_sample]}")
                    print(f"  output_ids={decoded_out_single}")
                num_samples_seen += 1
        else:
            pred_target_tokens = predict_translations(
                model=model,
                source_sequence=source_sequence,
                source_padding_mask=attention_mask,
                pad_token_id=tokenizer_meta.pad_token_id,
                eos_token_id=tokenizer_meta.eos_token_id,
                max_output_len=max_output_len,
            )
            input_text_strs = tokenizer.decode(source_sequence, skip_special_tokens=True)
            decoded_text_strs = tokenizer.decode(pred_target_tokens, skip_special_tokens=True)
            decoded_gt_strs = tokenizer.decode(labels, skip_special_tokens=True)
            for ind_s, (input_text, decoded_text, gt_text) in enumerate(
                zip(input_text_strs, decoded_text_strs, decoded_gt_strs)
            ):
                if num_samples_seen >= num_samples:
                    return
                sacre_bleu_score = sacre_bleu([decoded_text], [[gt_text]])
                if verbose:
                    print(f"\n[batch={ind_batch} sample={num_samples_seen}]")
                print(f"Input:  {input_text}")
                print(f"Output: {decoded_text}")
                print(f"GT:     {gt_text}")
                print(f"  SacreBLEU={sacre_bleu_score:.4f}")
                if verbose:
                    print(f"  input_ids={source_sequence[ind_s]}")
                    print(f"  output_ids={pred_target_tokens[ind_s]}")
                num_samples_seen += 1
