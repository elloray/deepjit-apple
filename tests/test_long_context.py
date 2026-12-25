import pytest

from deepjit_apple.attention import AttentionPlan
from deepjit_apple.benchmarks.benchmark import candidates


def test_long_pool_and_expansion():
    pytest.importorskip("deep_jit.coreai")
    pytest.importorskip("coreai")
    from deepjit_apple.benchmarks.graphs import CHUNKED, options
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


def test_offline_benchmark_report_and_veto(tmp_path, monkeypatch):
    """Run the CLI controller with synthetic rows and no model, device or monitor."""
    pytest.importorskip("deep_jit.coreai")
    pytest.importorskip("coreai")
    import json
    import sys
    from contextlib import nullcontext
    from deepjit_apple.benchmarks import benchmark, graphs, report, route
    from types import SimpleNamespace

    monkeypatch.setattr(benchmark, "environment", lambda: dict(hardware="test", memory=0,
                        toolchain={}, supply="test", macmon=None))
    monkeypatch.setattr(graphs, "graph", lambda *_: SimpleNamespace(snapshot=lambda: ("test", {})))
    monkeypatch.setattr(benchmark, "exclusive", nullcontext)
    monkeypatch.setattr(benchmark, "monitor", lambda path: nullcontext(path.touch()))
    monkeypatch.setattr(benchmark, "check_space", lambda _: None)
    pool = ["gpu/full", "ane/full", "ane/fixed"]
    monkeypatch.setattr(benchmark, "candidates", lambda *_: pool)

    def worker(job, timeout, *, fresh_root):
        assert job["long_context"] and job["ablate"] and job["invalidate_ane_cache"]
        assert fresh_root == tmp_path
        ms = 3 - pool.index(job["candidate"])
        rows = [dict(phase=p, start=0, end=2, warm=12, ms=ms, p95=ms, load_ms=9,
                     first_prefill_ms=5, process_peak_rss_bytes=2048) for p in job["phases"]]
        return dict(errors=[.001], cache="disk", recovered=ms == 1, rows=rows), None

    monkeypatch.setattr(benchmark, "child", worker)
    monkeypatch.setattr(sys, "argv", ["benchmark", "all", "--encoder", "--decoder", "4096",
                        "--out", str(tmp_path), "--calibration-seed", "1911", "--evaluation-seed", "71",
                        "--long-context", "--fresh-workers", "--invalidate-ane-cache"])
    benchmark.main()
    report.report(tmp_path)
    rows = json.loads((tmp_path / "summary.json").read_text())
    assert len(rows) == 12
    assert all(r["load_ms"] == 9 and r["first_prefill_ms"] == 5 for r in rows)
    assert all(r["recovered_rounds"] == (3 if r["candidate"] == "ane/fixed" else 0) for r in rows)
    path = tmp_path / "evaluate-decoder-4096.json"
    data = json.loads(path.read_text())
    assert route.verified(tmp_path, data["context"], "request16") == set(pool)
    data["errors"]["ane/fixed"] = [.005]
    path.write_text(json.dumps(data))
    assert route.verified(tmp_path, data["context"], "request16") == set(pool[:2])
