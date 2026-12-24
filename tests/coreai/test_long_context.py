import pytest

from deep_jit.coreai.attention import AttentionPlan
from examples.coreai.benchmark import candidates


def test_long_pool_and_expansion():
    pytest.importorskip("coreai")
    from examples.coreai.graphs import CHUNKED, options
    pool = candidates("encoder", True, True)
    assert len(set(pool)) == len(pool) == 9
    for name, (size, separate) in CHUNKED.items():
        assert "ane/" + name in pool
        assert options(name) == {"variant": name}
        plan = AttentionPlan(1, 12, 64, 4096, 4096, size, separate,
                             max_products=options(name, True)["max_products"])
        assert sum(plan.chunks()) == 4096
    with pytest.raises(ValueError, match="budget"):
        AttentionPlan(1, 12, 64, 4097, 4097, 128, True, 384).chunks()
    assert "ane/fixed_native" not in candidates("decoder", True, True)
    assert "ane/fixed" in candidates("decoder", True, True)
