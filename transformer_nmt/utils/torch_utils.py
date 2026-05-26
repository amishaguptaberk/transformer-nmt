import hashlib
import json
from typing import Any

import torch


def get_model_device(model: torch.nn.Module) -> torch.device:
    """Return the device of the first model parameter."""
    return next(model.parameters()).device


def count_model_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_hash_filename(params: dict[str, Any], prefix: str = "model", suffix: str = "") -> str:
    """Generate a deterministic filename from a parameter dict."""
    params_str = json.dumps(params, sort_keys=True)
    hash_str = hashlib.sha256(params_str.encode("utf-8")).hexdigest()
    return f"{prefix}_{hash_str[:16]}{suffix}"
