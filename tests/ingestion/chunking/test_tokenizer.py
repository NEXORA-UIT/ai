"""Unit tests for TokenCounter protocol and tokenizer wrappers."""

import pytest

from src.ingestion.chunking.tokenizer import (
    TiktokenTokenCounter,
    TokenCounter,
    WhitespaceTokenCounter,
)
from src.ingestion.exceptions import TokenizerLoadError


def test_whitespace_token_counter():
    counter: TokenCounter = WhitespaceTokenCounter()
    text = "Hệ thống quản lý Nexora"
    assert counter.count_tokens(text) == 5
    assert counter.name == "whitespace"
    assert counter.revision is None


def test_whitespace_token_counter_empty_text():
    counter = WhitespaceTokenCounter()
    assert counter.count_tokens("") == 0
    assert counter.count_tokens("   \n\t  ") == 0


def test_tokenizer_load_error(monkeypatch):
    def fail(*args):
        raise RuntimeError("No encoding available")

    monkeypatch.setattr("tiktoken.get_encoding", fail)
    with pytest.raises(TokenizerLoadError, match="Failed to load cl100k_base"):
        TiktokenTokenCounter()


def test_tiktoken_tokenizer_token_counting():
    tokenizer = TiktokenTokenCounter()
    assert tokenizer.name == "cl100k_base"
    assert tokenizer.revision

    text = "Hệ thống Nexora AI"
    # "Hệ", "thống", "Ne", "xor", "a", "AI" -> 6 content tokens
    count = tokenizer.count_tokens(text)
    assert count == len(tokenizer.encode_ids(text)) > 0

    # Empty text
    assert tokenizer.count_tokens("") == 0


def test_tiktoken_tokenizer_with_special_tokens():
    tokenizer = TiktokenTokenCounter()
    text = "Hệ thống"
    count_raw = tokenizer.count_tokens(text, add_special_tokens=False)
    count_special = tokenizer.count_tokens(text, add_special_tokens=True)
    # cl100k_base adds no model special tokens
    assert count_special == count_raw


def test_tiktoken_tokenizer_no_truncation_on_long_text():
    """Verify TiktokenTokenCounter does not truncate or pad counts on long text."""
    tokenizer = TiktokenTokenCounter()
    # 10,000 repetitions of word -> over 10,000 tokens (exceeds 8192 context limit)
    words = ["từ"] * 10000
    long_text = " ".join(words)
    count = tokenizer.count_tokens(long_text)
    # Must count all words without truncating to 8192 or 512
    assert count >= 10000
