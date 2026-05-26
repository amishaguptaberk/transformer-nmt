"""Offline SacreBLEU evaluation for a saved Transformer checkpoint.

Loads a trained model and computes SacreBLEU on the requested dataset split,
printing per-batch progress and a final score table.

Usage:
    python eval/evaluate_bleu.py \\
        --path_to_model_weights data/model_snapshots/<id>_weights.pth \\
        --path_to_model_meta    data/model_snapshots/<id>_meta.pth \\
        --dataset multi30k \\
        --split test \\
        --max_output_len 32

    # Evaluate on validation set:
    python eval/evaluate_bleu.py \\
        --path_to_model_weights data/model_snapshots/<id>_weights.pth \\
        --path_to_model_meta    data/model_snapshots/<id>_meta.pth \\
        --split val
"""
import argparse
import os
import sys
import time

import torch
from torchmetrics.text import SacreBLEUScore
from tqdm.auto import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from transformer_nmt.model.transformer import Transformer
from transformer_nmt.training.inference import predict_translations
from transformer_nmt.data.tokenizer import get_tokenizer_t5
from transformer_nmt.data.dataset import (
    get_dataset_multi30k, preprocess_dataset_multi30k,
    get_dataset_wmt14_en_fr, preprocess_dataset_wmt14_en_fr,
)
from transformer_nmt.utils.torch_utils import count_model_parameters, get_model_device


def evaluate(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    tokenizer,
    pad_token_id: int,
    eos_token_id: int,
    max_output_len: int,
    strip_case: bool,
) -> dict:
    """Run batched greedy decoding and compute SacreBLEU.

    Returns:
        dict with keys: score_sacre_bleu, dur_secs, throughput, num_samples.
    """
    device = get_model_device(model)
    model.eval()
    sacre_bleu = SacreBLEUScore(lowercase=strip_case)
    tic = time.time()

    for batch in tqdm(dataloader, desc="Evaluating"):
        source_sequence = batch["input_ids"].to(device=device)
        attention_mask = batch["attention_mask"].to(device=device)
        labels = batch["labels"]

        pred_tokens = predict_translations(
            model=model,
            source_sequence=source_sequence,
            source_padding_mask=attention_mask,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            max_output_len=max_output_len,
        )
        decoded_preds = tokenizer.decode(pred_tokens, skip_special_tokens=True)
        decoded_gts = tokenizer.decode(labels, skip_special_tokens=True)
        sacre_bleu.update(decoded_preds, [[g] for g in decoded_gts])

    dur = time.time() - tic
    n = len(dataloader.dataset)
    return {
        "score_sacre_bleu": float(sacre_bleu.compute()),
        "dur_secs": dur,
        "throughput": n / dur,
        "num_samples": n,
    }


def main():
    ap = argparse.ArgumentParser(description="Evaluate a trained Transformer with SacreBLEU")
    ap.add_argument("--path_to_model_weights", required=True)
    ap.add_argument("--path_to_model_meta", required=True)
    ap.add_argument("--dataset", choices=["multi30k", "wmt14_en_fr"], default="multi30k")
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("--max_output_len", type=int, default=32)
    ap.add_argument("--batchsize", type=int, default=128)
    ap.add_argument("--outdir_base", default="./data/")
    ap.add_argument("--device", choices=["cpu", "cuda"], default=None)
    args = ap.parse_args()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"Loading model meta: {args.path_to_model_meta}")
    model_meta = torch.load(args.path_to_model_meta)
    hp = model_meta["model_hyperparams"]

    tokenizer, tokenizer_meta = get_tokenizer_t5(
        cache_dir=os.path.join(args.outdir_base, "tokenizers", "hf_tokenizers"),
        strip_case=True,
    )

    cache_dir = os.path.join(args.outdir_base, "datasets", "hf_dataset_cache_dir")
    if args.dataset == "multi30k":
        ds = get_dataset_multi30k(cache_dir=cache_dir)
        ds_train, ds_val, ds_test = preprocess_dataset_multi30k(
            ds, tokenizer, max_seq_len=hp.get("max_seq_len", 32), strip_case=tokenizer_meta.strip_case
        )
    else:
        ds = get_dataset_wmt14_en_fr(cache_dir=cache_dir)
        ds_train, ds_val, ds_test = preprocess_dataset_wmt14_en_fr(
            ds, tokenizer, max_seq_len=hp.get("max_seq_len", 32), strip_case=tokenizer_meta.strip_case
        )

    split_map = {"train": ds_train, "val": ds_val, "test": ds_test}
    dataset_split = split_map[args.split]
    dataloader = torch.utils.data.DataLoader(dataset_split, batch_size=args.batchsize)

    model = Transformer(
        vocab_size=tokenizer_meta.vocab_size,
        n_layers=hp["n_layers"], n_heads=hp["n_heads"],
        d_model=hp["d_model"], d_filter=hp["d_filter"], dropout=hp["dropout"],
    )
    print(f"Parameters: {count_model_parameters(model):,}")
    model.load_state_dict(
        torch.load(args.path_to_model_weights, weights_only=True, map_location=device)
    )
    model = model.to(device)

    print(f"\nEvaluating on {args.dataset} ({args.split}), {len(dataset_split):,} samples...")
    results = evaluate(
        model=model,
        dataloader=dataloader,
        tokenizer=tokenizer,
        pad_token_id=tokenizer_meta.pad_token_id,
        eos_token_id=tokenizer_meta.eos_token_id,
        max_output_len=args.max_output_len,
        strip_case=tokenizer_meta.strip_case,
    )

    col = 16
    print(f"\n{'Metric':<25} {'Value':>{col}}")
    print("─" * (25 + col + 1))
    print(f"{'SacreBLEU':<25} {results['score_sacre_bleu']:>{col}.4f}")
    print(f"{'Samples':<25} {results['num_samples']:>{col},}")
    print(f"{'Throughput (ex/s)':<25} {results['throughput']:>{col}.1f}")
    print(f"{'Duration (s)':<25} {results['dur_secs']:>{col}.2f}")


if __name__ == "__main__":
    main()
