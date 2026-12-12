from __future__ import annotations

from .files import tokenizer_dir


class Qwen35Tokenizer:
    pad_token_id = 151643
    max_length = 1024

    def __init__(self):
        from transformers import AutoTokenizer

        from backend.huggingface import load_tokenizer

        self.inner = load_tokenizer(AutoTokenizer, tokenizer_dir())

    def __call__(self, texts, **kwargs):
        kwargs.setdefault("truncation", False)
        kwargs.setdefault("add_special_tokens", False)
        result = self.inner(texts, **kwargs)
        result["input_ids"] = [
            (tokens[: self.max_length] or [self.pad_token_id])
            for tokens in result["input_ids"]
        ]
        return result
