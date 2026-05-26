"""Interactive translation demo.

Load a trained model and translate text interactively, or translate a single
sentence via the --query flag.

Usage:
    # Interactive mode
    python demo.py --path_to_model_weights data/model_snapshots/<id>_weights.pth \\
                   --path_to_model_meta    data/model_snapshots/<id>_meta.pth

    # Single-sentence mode
    python demo.py --path_to_model_weights data/model_snapshots/<id>_weights.pth \\
                   --path_to_model_meta    data/model_snapshots/<id>_meta.pth \\
                   --query "Ein Hund spielt im Garten."
"""
import argparse
import os

import torch

from transformer_nmt.model.transformer import Transformer
from transformer_nmt.training.inference import predict_translations
from transformer_nmt.data.tokenizer import TokenizerMetadata, get_tokenizer_t5
from transformer_nmt.utils.torch_utils import count_model_parameters


def translate_query(
    query_str: str,
    model: torch.nn.Module,
    tokenizer,
    tokenizer_meta: TokenizerMetadata,
    max_output_len: int,
) -> str:
    """Translate a single input sentence.

    Args:
        query_str:      Source-language sentence.
        model:          Trained Transformer.
        tokenizer:      HuggingFace tokenizer.
        tokenizer_meta: TokenizerMetadata.
        max_output_len: Maximum output length in tokens.

    Returns:
        Translated string.
    """
    if tokenizer_meta.strip_case:
        query_str = query_str.lower()
    query_tokenized = tokenizer(
        text=[query_str],
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=max_output_len,
    )
    decoded_tokens = predict_translations(
        model=model,
        source_sequence=query_tokenized["input_ids"],
        source_padding_mask=query_tokenized["attention_mask"],
        pad_token_id=tokenizer_meta.pad_token_id,
        eos_token_id=tokenizer_meta.eos_token_id,
        max_output_len=max_output_len,
    )
    decoded_str = tokenizer.decode(decoded_tokens[0], skip_special_tokens=True)
    print(f"Input:       {query_str}")
    print(f"Translation: {decoded_str}")
    return decoded_str


def user_loop_translate(
    tokenizer,
    tokenizer_meta: TokenizerMetadata,
    model: torch.nn.Module,
    max_output_len: int,
):
    """Interactive translation loop. Enter 'q' to quit."""
    while True:
        query_str = input("\nEnter source text (or 'q' to quit): ")
        if query_str == "q":
            print("Exiting")
            return
        translate_query(
            query_str=query_str,
            model=model,
            tokenizer=tokenizer,
            tokenizer_meta=tokenizer_meta,
            max_output_len=max_output_len,
        )


def main():
    ap = argparse.ArgumentParser(description="Interactive neural machine translation demo")
    ap.add_argument("--path_to_model_weights", required=True, help="Path to saved .pth weights file")
    ap.add_argument("--path_to_model_meta", required=True, help="Path to saved .pth meta file")
    ap.add_argument("--outdir_base", default="./data/")
    ap.add_argument("--max_output_len", type=int, default=32)
    ap.add_argument("--query", help="Translate this single sentence and exit (skips interactive mode)")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = ap.parse_args()

    device = torch.device(args.device)

    print(f"Loading model meta: {args.path_to_model_meta}")
    model_meta = torch.load(args.path_to_model_meta)
    hp = model_meta["model_hyperparams"]
    print(f"Hyperparams: {hp}")

    tokenizer, tokenizer_meta = get_tokenizer_t5(
        cache_dir=os.path.join(args.outdir_base, "tokenizers", "hf_tokenizers"),
        strip_case=True,
    )

    model = Transformer(
        vocab_size=tokenizer_meta.vocab_size,
        n_layers=hp["n_layers"],
        n_heads=hp["n_heads"],
        d_model=hp["d_model"],
        d_filter=hp["d_filter"],
        dropout=hp["dropout"],
    )
    print(f"Parameters: {count_model_parameters(model):,}")
    print(f"Loading model weights: {args.path_to_model_weights}")
    model.load_state_dict(
        torch.load(args.path_to_model_weights, weights_only=True, map_location=device)
    )
    model = model.to(device=device)

    if args.query:
        translate_query(
            query_str=args.query,
            model=model,
            tokenizer=tokenizer,
            tokenizer_meta=tokenizer_meta,
            max_output_len=args.max_output_len,
        )
        return

    user_loop_translate(
        tokenizer=tokenizer,
        tokenizer_meta=tokenizer_meta,
        model=model,
        max_output_len=args.max_output_len,
    )


if __name__ == "__main__":
    main()
