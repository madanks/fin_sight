from src.core.disclaimer import SHORT_DISCLAIMER, TAX_DISCLAIMER, with_disclaimer


def test_adds_disclaimer():
    assert SHORT_DISCLAIMER in with_disclaimer("An ETF is a basket of assets.")


def test_does_not_add_twice():
    once = with_disclaimer("Answer")
    assert with_disclaimer(once) == once


def test_custom_disclaimer_is_used_once():
    out = with_disclaimer("Answer", TAX_DISCLAIMER)
    assert TAX_DISCLAIMER in out and SHORT_DISCLAIMER not in out
    assert with_disclaimer(out, TAX_DISCLAIMER) == out
