"""Train a Transformer for neural machine translation.

Supported datasets:
  --dataset multi30k     EN → DE (Multi30k, ~29k sentence pairs)
  --dataset wmt14_en_fr  EN → FR (WMT14, ~40M sentence pairs)

Example usage:
    python train.py --model_size large_v2 --num_train_epochs 40
    python train.py --model_size large_v2 --dataset wmt14_en_fr --num_train_epochs 20
    python train.py --model_size large_v2 --load_model_by_id large_v2_multi30k_<hash> --run_test_eval
"""
import argparse
import os
import time
from typing import Any, Optional

import torch
from tqdm.auto import tqdm
from torchmetrics.text import SacreBLEUScore

from transformer_nmt.model.transformer import Transformer
from transformer_nmt.training.trainer import TranslationLoss, get_hyperparams_from_model_size, create_lr_scheduler
from transformer_nmt.training.inference import predict_translations, predict_translation_single, visualize_predictions_translation
from transformer_nmt.data.tokenizer import TokenizerMetadata, get_tokenizer_t5
from transformer_nmt.data.dataset import (
    get_dataset_multi30k, preprocess_dataset_multi30k,
    get_dataset_wmt14_en_fr, preprocess_dataset_wmt14_en_fr,
)
from transformer_nmt.utils.torch_utils import count_model_parameters, get_hash_filename, get_model_device


def train_loop(
    model: torch.nn.Module,
    dataloader_train: torch.utils.data.DataLoader,
    dataloader_val: torch.utils.data.DataLoader,
    dataloader_test: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    criterion: torch.nn.Module,
    num_epochs: int,
    model_hyperparams: dict,
    tokenizer,
    tokenizer_meta: TokenizerMetadata,
    visualize_every_n_steps: int = 100,
    model_outdir: Optional[str] = None,
    model_id: Optional[str] = None,
    save_every_n_epochs: int = 10,
    val_every_n_epochs: int = 10,
    use_amp: bool = False,
    grad_scaler: Optional[torch.amp.GradScaler] = None,
    skip_save_model: bool = False,
    test_max_output_len: int = 32,
    use_gen_batch_infer: bool = True,
) -> tuple[list[dict], list[dict], dict]:
    tic_start = time.time()
    progress_bar = tqdm(range(len(dataloader_train) * num_epochs))
    device = get_model_device(model)
    train_metas = []
    val_metas = []

    if (not skip_save_model) and (save_every_n_epochs > 0):
        assert model_outdir is not None and model_id is not None
        os.makedirs(model_outdir, exist_ok=True)

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        train_meta_cur = {"losses": [], "epoch": epoch, "visualize_every_n_steps": visualize_every_n_steps}

        for batch_idx, batch in enumerate(dataloader_train):
            source_sequence = batch["input_ids"].to(device=device, non_blocking=True)
            labels = batch["labels"].to(device=device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device=device, non_blocking=True)
            decoder_mask = labels != 0

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                outputs = model(
                    source_sequence=source_sequence,
                    target_sequence=labels,
                    encoder_mask=attention_mask,
                    decoder_mask=decoder_mask,
                    mask_future=True,
                    shift_target_sequence_right=True,
                )
                loss = criterion(outputs, labels)

            if grad_scaler is not None:
                grad_scaler.scale(loss).backward()
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                loss.backward()
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            total_loss += loss.item()
            progress_bar.update(1)

            if (batch_idx % visualize_every_n_steps == 0) or batch_idx == len(dataloader_train) - 1:
                avg_loss = total_loss / (batch_idx + 1)
                print(
                    f"[epoch={epoch+1}/{num_epochs}] batch={batch_idx+1}/{len(dataloader_train)} "
                    f"loss={avg_loss:.4f} lr={scheduler.get_last_lr()}"
                )
                train_meta_cur["losses"].append(avg_loss)

        avg_train_loss = total_loss / len(dataloader_train)
        print(f"Epoch {epoch+1}/{num_epochs} — train loss={avg_train_loss:.4f}")

        if (val_every_n_epochs > 0 and epoch % val_every_n_epochs == 0) or epoch == num_epochs - 1:
            val_meta = test_loop(
                model, criterion, dataloader_val,
                tokenizer=tokenizer, tokenizer_meta=tokenizer_meta,
                use_amp=use_amp, max_output_len=test_max_output_len,
                calculate_sacre_bleu=True, use_gen_batch_infer=use_gen_batch_infer,
            )
            val_meta["epoch"] = epoch
            print(
                f"Epoch {epoch+1}/{num_epochs} — val SacreBLEU={val_meta['score_sacre_bleu']:.4f} "
                f"loss={val_meta['avg_loss']:.4f} ({val_meta['dur_total_secs']:.2f}s)"
            )
            val_metas.append(val_meta)

        train_meta_cur["avg_loss"] = avg_train_loss
        train_metas.append(train_meta_cur)

        if (save_every_n_epochs > 0) and ((epoch % save_every_n_epochs == 0) or epoch == num_epochs - 1) and not skip_save_model:
            prefix = f"{model_id}_epoch{epoch:04d}"
            torch.save(model.state_dict(), os.path.join(model_outdir, f"{prefix}_weights.pth"))
            torch.save(
                {"train_metas": train_metas, "val_metas": val_metas, "model_hyperparams": model_hyperparams},
                os.path.join(model_outdir, f"{prefix}_meta.pth"),
            )
            print(f"Saved checkpoint: {prefix}")

    dur_train = time.time() - tic_start
    test_meta = test_loop(
        model, criterion, dataloader_test,
        tokenizer=tokenizer, tokenizer_meta=tokenizer_meta,
        use_amp=use_amp, max_output_len=test_max_output_len,
        use_gen_batch_infer=use_gen_batch_infer,
    )
    test_meta["epoch"] = num_epochs
    dur_total = time.time() - tic_start
    tput = len(dataloader_train.dataset) / dur_train
    print(
        f"Training complete! {dur_total:.2f}s. "
        f"train loss={train_metas[-1]['avg_loss']:.4f}. "
        f"val SacreBLEU={val_metas[-1]['score_sacre_bleu']:.4f}. "
        f"test SacreBLEU={test_meta['score_sacre_bleu']:.4f}. "
        f"tput={tput:.2f} ex/s"
    )
    print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e6:.1f} MB")
    return train_metas, val_metas, test_meta


def test_loop(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    tokenizer,
    tokenizer_meta: TokenizerMetadata,
    use_amp: bool = False,
    max_output_len: int = 32,
    calculate_sacre_bleu: bool = True,
    use_gen_batch_infer: bool = True,
) -> dict[str, Any]:
    progress_bar = tqdm(range(len(dataloader)))
    device = get_model_device(model)
    model.eval()
    total_loss = 0
    tic = time.time()
    sacre_bleu = SacreBLEUScore(lowercase=tokenizer_meta.strip_case)

    for batch_idx, batch in enumerate(dataloader):
        with torch.no_grad():
            source_sequence = batch["input_ids"].to(device=device)
            labels = batch["labels"].to(device=device)
            attention_mask = batch["attention_mask"].to(device=device)
            decoder_mask = labels != 0

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                outputs = model(
                    source_sequence=source_sequence,
                    target_sequence=labels,
                    encoder_mask=attention_mask,
                    decoder_mask=decoder_mask,
                    mask_future=True,
                    shift_target_sequence_right=True,
                )
                loss = criterion(outputs, labels)

            if calculate_sacre_bleu:
                if not use_gen_batch_infer:
                    for i in range(source_sequence.shape[0]):
                        pred = predict_translation_single(
                            model, source_sequence[i], attention_mask[i],
                            tokenizer_meta.pad_token_id, tokenizer_meta.eos_token_id, max_output_len,
                        )
                        sacre_bleu.update(
                            [tokenizer.decode(pred, skip_special_tokens=True)],
                            [[tokenizer.decode(labels[i], skip_special_tokens=True)]],
                        )
                else:
                    pred_tokens = predict_translations(
                        model, source_sequence, attention_mask,
                        tokenizer_meta.pad_token_id, tokenizer_meta.eos_token_id, max_output_len,
                    )
                    decoded = tokenizer.decode(pred_tokens, skip_special_tokens=True)
                    gts = tokenizer.decode(labels, skip_special_tokens=True)
                    sacre_bleu.update(decoded, [[g] for g in gts])

        total_loss += loss.item()
        progress_bar.update(1)

    dur = time.time() - tic
    return {
        "avg_loss": total_loss / len(dataloader),
        "dur_total_secs": dur,
        "throughput": len(dataloader.dataset) / dur,
        "score_sacre_bleu": sacre_bleu.compute() if calculate_sacre_bleu else -1,
    }


def create_argument_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train a Transformer for neural machine translation")
    ap.add_argument("--dataset", choices=["multi30k", "wmt14_en_fr"], default="multi30k",
                    help="Dataset to train on (default: multi30k EN-DE)")
    ap.add_argument("--load_model", action="store_true")
    ap.add_argument("--load_model_by_id", help="Load saved model by id string")
    ap.add_argument("--run_test_eval", action="store_true")
    ap.add_argument("--model_size", required=True, help="Model size (e.g. large_v2, larger_v3)")
    ap.add_argument("--dbg_try_overfit", action="store_true")
    ap.add_argument("--num_train_epochs", type=int, default=40)
    ap.add_argument("--save_every_n_epochs", type=int, default=20)
    ap.add_argument("--use_amp", action="store_true")
    ap.add_argument("--batchsize_train", type=int, default=128)
    ap.add_argument("--batchsize_val", type=int, default=128)
    ap.add_argument("--batchsize_test", type=int, default=128)
    ap.add_argument("--max_seq_len", type=int, default=32)
    ap.add_argument("--skip_save_model", action="store_true")
    ap.add_argument("--test_max_output_len", type=int, default=32)
    ap.add_argument("--use_gen_single_infer", action="store_true",
                    help="Use slow single-item inference (for debugging)")
    ap.add_argument("--visualize_every_n_steps", type=int, default=100)
    ap.add_argument("--val_every_n_epochs", type=int, default=10)
    ap.add_argument("--outdir_base", default="./data/")
    ap.add_argument("--device", choices=["cpu", "cuda"])
    ap.add_argument("--no_shuffle_train", action="store_true")
    ap.add_argument("--train_dataloader_num_workers", type=int, default=2)
    return ap


def main():
    ap = create_argument_parser()
    args = ap.parse_args()

    use_gen_batch_infer = not args.use_gen_single_infer
    outdir_base = args.outdir_base
    cache_dir = os.path.join(outdir_base, "datasets", "hf_dataset_cache_dir")

    tokenizer, tokenizer_meta = get_tokenizer_t5(
        cache_dir=os.path.join(outdir_base, "tokenizers", "hf_tokenizers"),
        strip_case=True,
    )

    if args.dataset == "multi30k":
        ds = get_dataset_multi30k(cache_dir=cache_dir)
        ds_train, ds_val, ds_test = preprocess_dataset_multi30k(
            ds, tokenizer, max_seq_len=args.max_seq_len, strip_case=tokenizer_meta.strip_case
        )
        dataset_tag = "multi30k"
    else:
        ds = get_dataset_wmt14_en_fr(cache_dir=cache_dir)
        ds_train, ds_val, ds_test = preprocess_dataset_wmt14_en_fr(
            ds, tokenizer, max_seq_len=args.max_seq_len, strip_case=tokenizer_meta.strip_case
        )
        dataset_tag = "wmt14_en_fr"

    if args.dbg_try_overfit:
        print("!!!! Restricting to first train row (--dbg_try_overfit) !!!!")
        ds_train = ds_train.select(range(1))

    shuffle_train = not args.no_shuffle_train
    dataloader_train = torch.utils.data.DataLoader(
        ds_train, batch_size=args.batchsize_train, shuffle=shuffle_train,
        num_workers=args.train_dataloader_num_workers, pin_memory=True,
    )
    dataloader_val = torch.utils.data.DataLoader(ds_val, batch_size=args.batchsize_val)
    dataloader_test = torch.utils.data.DataLoader(ds_test, batch_size=args.batchsize_test)

    d_model, n_heads, n_layers, d_filter, dropout, lr_base = get_hyperparams_from_model_size(args.model_size)

    model = Transformer(
        vocab_size=tokenizer_meta.vocab_size,
        n_layers=n_layers, n_heads=n_heads, d_model=d_model, d_filter=d_filter, dropout=dropout,
    )
    print(f"Parameters: {count_model_parameters(model):,}")

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model = model.to(device)

    eps, betas = 1e-9, (0.9, 0.98)
    lr_warmup_steps = 1000
    lr_strategy = "transformers_paper"
    weight_decay = 0.01
    if lr_strategy == "transformers_paper":
        lr_base = 1.0

    no_decay = ["bias", "LayerNorm.weight"]
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": weight_decay},
            {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
        ],
        betas=betas, lr=lr_base, eps=eps,
    )
    scheduler = create_lr_scheduler(
        args=args, lr_strategy=lr_strategy, d_model=d_model,
        lr_warmup_steps=lr_warmup_steps, optimizer=optimizer,
    )
    criterion = TranslationLoss(pad_token_id=tokenizer_meta.pad_token_id).to(device=device)

    outdir_snapshots = os.path.join(outdir_base, "model_snapshots")
    model_hyperparams = {
        "d_model": d_model, "n_heads": n_heads, "n_layers": n_layers, "d_filter": d_filter,
        "dropout": dropout, "num_epochs": args.num_train_epochs, "lr_base": lr_base,
        "shuffle_train": shuffle_train, "max_seq_len": args.max_seq_len,
        "batchsize_train": args.batchsize_train, "strip_case": tokenizer_meta.strip_case,
        "optimizer_method": "AdamW", "weight_decay": weight_decay, "lr_strategy": lr_strategy,
        "save_every_n_epochs": args.save_every_n_epochs, "use_amp": args.use_amp,
        "dataset": args.dataset,
    }
    model_fname_prefix = f"{args.model_size}_{dataset_tag}"
    if args.load_model_by_id:
        model_id = args.load_model_by_id
    else:
        model_id = get_hash_filename(params=model_hyperparams, prefix=model_fname_prefix)

    weights_path = os.path.join(outdir_snapshots, f"{model_id}_weights.pth")
    meta_path = os.path.join(outdir_snapshots, f"{model_id}_meta.pth")

    if not args.load_model and not args.load_model_by_id:
        grad_scaler = torch.amp.GradScaler("cuda", enabled=args.use_amp) if args.use_amp else None
        train_metas, val_metas, test_meta = train_loop(
            model=model,
            dataloader_train=dataloader_train, dataloader_val=dataloader_val, dataloader_test=dataloader_test,
            optimizer=optimizer, scheduler=scheduler, criterion=criterion,
            num_epochs=args.num_train_epochs, model_hyperparams=model_hyperparams,
            tokenizer=tokenizer, tokenizer_meta=tokenizer_meta,
            model_outdir=outdir_snapshots, model_id=model_id,
            save_every_n_epochs=args.save_every_n_epochs, use_amp=args.use_amp,
            grad_scaler=grad_scaler, skip_save_model=args.skip_save_model,
            test_max_output_len=args.test_max_output_len, use_gen_batch_infer=use_gen_batch_infer,
            visualize_every_n_steps=args.visualize_every_n_steps, val_every_n_epochs=args.val_every_n_epochs,
        )
        if not args.skip_save_model:
            os.makedirs(outdir_snapshots, exist_ok=True)
            torch.save(model.state_dict(), weights_path)
            torch.save({"train_metas": train_metas, "val_metas": val_metas, "test_meta": test_meta, "model_hyperparams": model_hyperparams}, meta_path)
            print(f"Saved final model: {model_id}")
    else:
        print(f"Loading weights: {weights_path}")
        model.load_state_dict(torch.load(weights_path, weights_only=True))
        saved = torch.load(meta_path)
        train_metas, val_metas, test_meta = saved["train_metas"], saved["val_metas"], saved["test_meta"]
        print(f"Hyperparams: {saved['model_hyperparams']}")
        if args.run_test_eval:
            test_meta = test_loop(
                model, criterion, dataloader_test, tokenizer=tokenizer, tokenizer_meta=tokenizer_meta,
                use_amp=args.use_amp, max_output_len=args.test_max_output_len, use_gen_batch_infer=use_gen_batch_infer,
            )
            print(f"Test SacreBLEU={test_meta['score_sacre_bleu']:.4f} loss={test_meta['avg_loss']:.4f}")

    print("\nSample translations (test set):")
    visualize_predictions_translation(
        model=model, tokenizer=tokenizer, tokenizer_meta=tokenizer_meta,
        dataloader=dataloader_test, num_samples=5, max_output_len=args.max_seq_len,
        use_gen_batch_infer=use_gen_batch_infer, verbose=False,
    )


if __name__ == "__main__":
    main()
