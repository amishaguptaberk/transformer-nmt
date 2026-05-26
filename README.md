# Transformer NMT

A PyTorch encoder-decoder Transformer for neural machine translation, implementing the architecture from "Attention Is All You Need" (Vaswani et al., 2017).

Supports two translation directions:
- **EN → DE** via [Multi30k](https://github.com/multi30k/dataset) (~29k sentence pairs)
- **EN → FR** via [WMT14](https://huggingface.co/datasets/wmt/wmt14) (~40M sentence pairs)

## Architecture

```
transformer_nmt/
├── model/
│   ├── attention.py     # AttentionQKV, MultiHeadProjection, MultiHeadAttention
│   ├── transformer.py   # PositionEmbedding, encoder/decoder blocks, Transformer
│   └── utils.py         # Mask utilities, EmbeddingTranspose
├── training/
│   ├── trainer.py       # TranslationLoss, LR schedule, model size configs
│   └── inference.py     # Greedy autoregressive decoding (single + batched)
├── data/
│   ├── dataset.py       # Multi30k and WMT14 loading + tokenization
│   └── tokenizer.py     # T5 SentencePiece tokenizer wrapper
└── utils/
    └── torch_utils.py   # Parameter count, device helpers
```

### Key design choices

| Component | Implementation |
|---|---|
| Positional encoding | Sinusoidal (fixed, no learned parameters) |
| Normalization | Pre-LayerNorm (more stable than post-LayerNorm) |
| Projection layers | Weight-normed linear (Q, K, V, output) |
| Embedding tying | Encoder, decoder input, and output projection share one table |
| LR schedule | Transformer paper warmup + inverse-sqrt decay |
| Optimizer | AdamW (β₁=0.9, β₂=0.98, ε=1e-9, no decay on bias/LayerNorm) |
| Mixed precision | `torch.autocast` + `GradScaler` via `--use_amp` |

## Quick start

```bash
pip install -r requirements.txt
```

### Train

```bash
# EN → DE on Multi30k
python train.py --model_size large_v2 --num_train_epochs 40

# EN → FR on WMT14
python train.py --model_size large_v2 --dataset wmt14_en_fr --num_train_epochs 20 --use_amp

# With GPU
python train.py --model_size larger_v3 --device cuda --use_amp --num_train_epochs 100
```

### Model sizes

| Name | d_model | n_heads | n_layers | d_filter | ~Params |
|---|---|---|---|---|---|
| tiny | 8 | 2 | 2 | 32 | 260K |
| small_v2 | 64 | 8 | 2 | 256 | 2.3M |
| large_v2 | 256 | 4 | 2 | 1024 | 11.9M |
| larger_v3 | 512 | 8 | 3 | 2048 | 38.5M |
| xlarge | 512 | 8 | 6 | 2048 | 60.6M |
| xxlarge | 1024 | 16 | 6 | 4096 | 209M |

### Evaluate

```bash
python eval/evaluate_bleu.py \
    --path_to_model_weights data/model_snapshots/<id>_weights.pth \
    --path_to_model_meta    data/model_snapshots/<id>_meta.pth \
    --split test
```

Sample output:
```
Metric                      Value
──────────────────────────────────
SacreBLEU                  0.2814
Samples                    1,000
Throughput (ex/s)           487.3
Duration (s)                 2.05
```

### Interactive demo

```bash
# Translate a single sentence
python demo.py \
    --path_to_model_weights data/model_snapshots/<id>_weights.pth \
    --path_to_model_meta    data/model_snapshots/<id>_meta.pth \
    --query "Two dogs are running in the park."

# Interactive loop
python demo.py \
    --path_to_model_weights data/model_snapshots/<id>_weights.pth \
    --path_to_model_meta    data/model_snapshots/<id>_meta.pth
```

### Programmatic usage

```python
from transformer_nmt import Transformer
from transformer_nmt.training.inference import predict_translations

model = Transformer(vocab_size=32100, n_layers=2, n_heads=4, d_model=256, d_filter=1024)

# Greedy decoding
translations = predict_translations(
    model=model,
    source_sequence=source_ids,      # [batch, src_len]
    source_padding_mask=src_mask,    # [batch, src_len]
    pad_token_id=0,
    eos_token_id=1,
    max_output_len=32,
)
```

## Data

Both datasets are downloaded automatically on first run into `data/hf_dataset_cache_dir/`. Model checkpoints are saved to `data/model_snapshots/`.

Tokenizer: T5-small SentencePiece (32,100-token shared vocabulary for both source and target).
