import torch


def create_lr_scheduler(
    args,
    lr_strategy: str,
    d_model: int,
    lr_warmup_steps: int,
    optimizer: torch.optim.Optimizer,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Create a learning rate scheduler.

    Args:
        args:            Parsed argument namespace (must have num_train_epochs).
        lr_strategy:     Scheduling strategy. Currently only "transformers_paper".
        d_model:         Token embedding dimensionality.
        lr_warmup_steps: Number of linear warmup steps.
        optimizer:       Optimizer to attach the scheduler to.

    Returns:
        LRScheduler.
    """

    def lr_lambda(current_step: int, d_model: int, warmup_steps: int, step_scale: float = 1.0) -> float:
        effective_step = (current_step + 1) * step_scale
        return d_model ** -0.5 * min(effective_step ** -0.5, effective_step * warmup_steps ** -1.5)

    # Multi30k: ~227 batches/epoch; scale so the LR curve matches the original paper's 100k steps.
    lr_step_scale = 100000 / (227 * args.num_train_epochs)

    if lr_strategy == "transformers_paper":
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda step: lr_lambda(step, d_model=d_model, warmup_steps=lr_warmup_steps, step_scale=lr_step_scale),
        )
    else:
        raise ValueError(f"Unrecognized lr_strategy: {lr_strategy}")
    return scheduler


def get_hyperparams_from_model_size(model_size: str) -> tuple[int, int, int, int, float, float]:
    """Return architecture hyperparameters for a named model size.

    Args:
        model_size: One of: tiny, small_v2, large_v2, larger_v3, larger_v4,
                    larger_v5, xlarge, xxlarge.

    Returns:
        (d_model, n_heads, n_layers, d_filter, dropout, lr_base)
    """
    dropout = 0.2
    if model_size == "tiny":
        d_model, n_heads, n_layers, d_filter, lr_base = 8, 2, 2, 32, 2.5e-4
    elif model_size == "small_v2":
        d_model, n_heads, n_layers, d_filter, lr_base = 64, 8, 2, 256, 2.5e-4
    elif model_size == "large_v2":
        d_model, n_heads, n_layers, d_filter, lr_base = 256, 4, 2, 1024, 2.5e-4
    elif model_size == "larger_v3":
        d_model, n_heads, n_layers, d_filter, lr_base = 512, 8, 3, 2048, 2.5e-4
    elif model_size == "larger_v4":
        d_model, n_heads, n_layers, d_filter, lr_base = 256, 8, 3, 2048, 2.5e-4
    elif model_size == "larger_v5":
        d_model, n_heads, n_layers, d_filter, lr_base = 512, 8, 2, 2048, 2.5e-4
    elif model_size == "xlarge":
        d_model, n_heads, n_layers, d_filter, lr_base = 512, 8, 6, 2048, 2.5e-4
    elif model_size == "xxlarge":
        d_model, n_heads, n_layers, d_filter, lr_base = 1024, 16, 6, 4096, 2.5e-4
        dropout = 0.3
    else:
        raise RuntimeError(f"Unexpected model_size: {model_size}")
    return d_model, n_heads, n_layers, d_filter, dropout, lr_base


class TranslationLoss(torch.nn.Module):
    """Cross-entropy loss that ignores pad tokens."""

    def __init__(self, pad_token_id: int):
        super().__init__()
        self.loss_ce = torch.nn.CrossEntropyLoss(ignore_index=pad_token_id)

    def forward(self, pred_logits: torch.Tensor, target_labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_logits:   [batch, tgt_len, vocab_size]
            target_labels: [batch, tgt_len]

        Returns:
            loss: scalar tensor.
        """
        return self.loss_ce(
            pred_logits.view(-1, pred_logits.shape[-1]),
            target_labels.view(-1),
        )
