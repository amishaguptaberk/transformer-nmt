"""Dataset loading and preprocessing for Multi30k (EN-DE) and WMT14 (EN-FR)."""

import datasets

DEFAULT_HF_DATASETS_CACHE_DIR = "./data/hf_dataset_cache_dir/"


# ── Multi30k (EN-DE) ─────────────────────────────────────────────────────────

def get_dataset_multi30k(
    cache_dir: str = DEFAULT_HF_DATASETS_CACHE_DIR,
) -> datasets.DatasetDict:
    return datasets.load_dataset("bentrevett/multi30k", cache_dir=cache_dir)


def _encode_multi30k(examples, tokenizer, max_seq_len: int, strip_case: bool = False):
    text_en = examples["en"]
    text_de = examples["de"]
    if strip_case:
        text_en = [t.lower() for t in text_en]
        text_de = [t.lower() for t in text_de]
    return tokenizer(
        text=text_en,
        text_target=text_de,
        truncation=True,
        padding="max_length",
        max_length=max_seq_len,
    )


def _preprocess_split_multi30k(
    ds_split: datasets.Dataset,
    tokenizer,
    max_seq_len: int,
    strip_case: bool = False,
) -> datasets.Dataset:
    ds_tokenized = ds_split.map(
        lambda ex: _encode_multi30k(ex, tokenizer, max_seq_len, strip_case),
        batched=True,
    )
    dataset = ds_tokenized.select_columns(["input_ids", "attention_mask", "labels", "en", "de"])
    return dataset.with_format(type="torch")


def preprocess_dataset_multi30k(
    ds: datasets.DatasetDict,
    tokenizer,
    max_seq_len: int,
    strip_case: bool = False,
) -> tuple:
    """Tokenize and format Multi30k.

    Args:
        ds:          DatasetDict from get_dataset_multi30k().
        tokenizer:   HuggingFace tokenizer.
        max_seq_len: Truncate/pad sequences to this length.
        strip_case:  Lowercase text before tokenizing.

    Returns:
        (ds_train, ds_val, ds_test)
    """
    return (
        _preprocess_split_multi30k(ds["train"], tokenizer, max_seq_len, strip_case),
        _preprocess_split_multi30k(ds["validation"], tokenizer, max_seq_len, strip_case),
        _preprocess_split_multi30k(ds["test"], tokenizer, max_seq_len, strip_case),
    )


# ── WMT14 (EN-FR) ────────────────────────────────────────────────────────────

def get_dataset_wmt14_en_fr(
    cache_dir: str = DEFAULT_HF_DATASETS_CACHE_DIR,
) -> datasets.DatasetDict:
    return datasets.load_dataset("wmt/wmt14", "fr-en", cache_dir=cache_dir)


def _encode_wmt14_en_fr(examples, tokenizer, max_seq_len: int, strip_case: bool = False):
    # WMT14 stores text under examples["translation"]["en"] / ["fr"]
    text_en = [ex["en"] for ex in examples["translation"]]
    text_fr = [ex["fr"] for ex in examples["translation"]]
    if strip_case:
        text_en = [t.lower() for t in text_en]
        text_fr = [t.lower() for t in text_fr]
    return tokenizer(
        text=text_en,
        text_target=text_fr,
        truncation=True,
        padding="max_length",
        max_length=max_seq_len,
    )


def _preprocess_split_wmt14_en_fr(
    ds_split: datasets.Dataset,
    tokenizer,
    max_seq_len: int,
    strip_case: bool = False,
) -> datasets.Dataset:
    ds_tokenized = ds_split.map(
        lambda ex: _encode_wmt14_en_fr(ex, tokenizer, max_seq_len, strip_case),
        batched=True,
        remove_columns=ds_split.column_names,
    )
    return ds_tokenized.with_format(type="torch")


def preprocess_dataset_wmt14_en_fr(
    ds: datasets.DatasetDict,
    tokenizer,
    max_seq_len: int,
    strip_case: bool = False,
) -> tuple:
    """Tokenize and format WMT14 EN-FR.

    Args:
        ds:          DatasetDict from get_dataset_wmt14_en_fr().
        tokenizer:   HuggingFace tokenizer.
        max_seq_len: Truncate/pad sequences to this length.
        strip_case:  Lowercase text before tokenizing.

    Returns:
        (ds_train, ds_val, ds_test)
    """
    return (
        _preprocess_split_wmt14_en_fr(ds["train"], tokenizer, max_seq_len, strip_case),
        _preprocess_split_wmt14_en_fr(ds["validation"], tokenizer, max_seq_len, strip_case),
        _preprocess_split_wmt14_en_fr(ds["test"], tokenizer, max_seq_len, strip_case),
    )
