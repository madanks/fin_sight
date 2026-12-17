import pytest

from src.utils.validation import ValidationError, clean_query, clean_ticker


def test_clean_query_trims_and_collapses_spaces():
    assert clean_query("  what   is  an ETF?  ").text == "what is an ETF?"


def test_clean_query_removes_control_characters():
    assert clean_query("hello\x00 world\x07").text == "hello world"


@pytest.mark.parametrize("bad", ["", "   ", "\n\t"])
def test_clean_query_rejects_empty(bad):
    with pytest.raises(ValidationError):
        clean_query(bad)


def test_clean_query_rejects_non_text():
    with pytest.raises(ValidationError):
        clean_query(None)


def test_clean_query_rejects_too_long():
    with pytest.raises(ValidationError, match="too long"):
        clean_query("a" * 11, max_chars=10)


@pytest.mark.parametrize("raw,expected", [("aapl", "AAPL"), (" brk.b ", "BRK.B"), ("BF-B", "BF-B")])
def test_clean_ticker_accepts_valid(raw, expected):
    assert clean_ticker(raw) == expected


@pytest.mark.parametrize("bad", ["", "TOOLONGSYMBOL", "AA PL", "123", "A$"])
def test_clean_ticker_rejects_invalid(bad):
    with pytest.raises(ValidationError):
        clean_ticker(bad)


def test_clean_ticker_rejects_non_text():
    with pytest.raises(ValidationError):
        clean_ticker(42)
