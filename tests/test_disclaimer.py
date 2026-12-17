from src.core.disclaimer import SHORT_DISCLAIMER, with_disclaimer


def test_adds_disclaimer():
    assert SHORT_DISCLAIMER in with_disclaimer("An ETF is a basket of assets.")


def test_does_not_add_twice():
    once = with_disclaimer("Answer")
    assert with_disclaimer(once) == once
