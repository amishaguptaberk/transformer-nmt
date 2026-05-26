"""T5 SentencePiece tokenizer utilities."""

from dataclasses import dataclass
from transformers import AutoTokenizer

DEFAULT_HF_TOKENIZER_CACHE_DIR = "./data/hf_tokenizers/"


@dataclass
class TokenizerMetadata:
    vocab_size: int
    pad_token: str
    pad_token_id: int
    eos_token: str
    eos_token_id: int
    strip_case: bool


def get_tokenizer_t5(
    cache_dir: str = DEFAULT_HF_TOKENIZER_CACHE_DIR,
    strip_case: bool = False,
) -> tuple:
    """Load the T5-small SentencePiece tokenizer.

    Uses PAD=0, EOS=1 (no explicit BOS token).

    Args:
        cache_dir:   Directory to cache the downloaded tokenizer.
        strip_case:  If True, lowercase all text before tokenization.

    Returns:
        (tokenizer, TokenizerMetadata)
    """
    tokenizer = AutoTokenizer.from_pretrained("t5-small", cache_dir=cache_dir)
    pad_token = tokenizer.special_tokens_map["pad_token"]
    pad_token_id = tokenizer.vocab[pad_token]
    eos_token = tokenizer.special_tokens_map["eos_token"]
    eos_token_id = tokenizer.vocab[eos_token]
    tokenizer_meta = TokenizerMetadata(
        vocab_size=tokenizer.vocab_size,
        pad_token=pad_token,
        pad_token_id=pad_token_id,
        eos_token=eos_token,
        eos_token_id=eos_token_id,
        strip_case=strip_case,
    )
    return tokenizer, tokenizer_meta
