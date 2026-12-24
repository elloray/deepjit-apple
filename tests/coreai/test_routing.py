import json
from datetime import datetime, timezone

import pytest
from deep_jit.coreai.routing import Router, scores
from examples.coreai.power import integrate, read_log


def rows_for(name, latency, energy, phase="encode"):
    return [dict(candidate=name, round=i, ms=latency, mj=energy, max_error=.001, phase=phase)
            for i in range(3)]


def test_plans(tmp_path):
    def router(n=4):
        return Router(tmp_path, {"length": n}, ["gpu/base", "ane/heads"])

    assert not router().choose().calibrated
    rows = rows_for("gpu/base", 1, 3) + rows_for("ane/heads", 2, 1)
    router().fit(rows, "encode")
    assert router().choose("latency").device == "gpu"
    assert router().choose("energy").device == "ane"
    assert router().choose("balanced").device == "ane"
    assert router().choose("energy", "gpu").device == "gpu"
    assert not router(8).choose().calibrated
    rows[-1]["max_error"] = .005
    router().fit(rows, "encode", failed={"ane/heads"})
    assert router().choose("energy").device == "gpu"
    with pytest.raises(RuntimeError):
        router().choose("latency", "ane")
    router().fit(rows_for("gpu/base", 1, None), "encode")
    assert "fallback" in router().choose("balanced").reason
    assert not router().choose("energy").calibrated
    router().path.write_text("{")
    assert not router().choose().calibrated


def test_edp_and_noise(tmp_path):
    rows = rows_for("gpu/a", 1, 3)
    rows[0].update(ms=3, mj=1)
    rows[1].update(ms=2, mj=2)
    assert scores(rows, "encode", "balanced") == [3, 4, 3]
    assert not scores(rows[:2], "encode", "latency")
    r = Router(tmp_path, {}, ["gpu/a", "ane/b"])
    r.fit(rows + rows_for("ane/b", 1.99, 2), "encode")
    assert "retain" in r.choose().reason


def test_request_confirmation(tmp_path):
    r = Router(tmp_path, {"steps": 16}, ["gpu/a", "ane/b"])
    rows = []
    for c, step, request in [("gpu/a", 1, 22), ("ane/b", .9, 26)]:
        rows += rows_for(c, 4, 10, "prefill")
        rows += rows_for(c, step, 3, "decode")
        rows += rows_for(c, request, 59, "request16")
    plan = r.fit(rows, "request16", 16)["auto/latency"]
    assert plan["predicted"] == "ane/b"
    assert r.choose().candidate == "gpu/a"


def test_trim(tmp_path):
    path = tmp_path / "test.jsonl"
    log = [dict(timestamp=datetime.fromtimestamp(t/10, timezone.utc).isoformat(),
                chip_power=2, cpu_power=.5, gpu_power=1, ane_power=0) for t in range(21)]
    path.write_text("".join(json.dumps(x) + "\n" for x in log))
    samples = read_log(path)
    r = integrate(dict(start=0, end=2, ms=4), samples)
    assert r["samples"] == 17 and r["mj"] == 8
    assert integrate(dict(start=0, end=1, ms=4), samples)["mj"] is None


def test_malformed_and_stale(tmp_path):
    r = Router(tmp_path, {"steps": 16}, ["gpu/a", "ane/b"])
    r.fit(rows_for("ane/b", 1, 5) + rows_for("gpu/a", 2, 8), "encode")
    data = json.loads(r.path.read_text())
    data["plans"]["auto/latency"]["candidate"] = "gpu/unavailable"
    r.path.write_text(json.dumps(data))
    assert not r.choose().calibrated
    data["key"] = "old toolchain"
    r.path.write_text(json.dumps(data))
    assert not r.choose("energy").calibrated


def test_incomplete_measurements(tmp_path):
    r = Router(tmp_path, {"length": 64}, ["gpu/a", "ane/b"])
    rows = rows_for("gpu/a", 2, 4) + rows_for("ane/b", 1, None)
    r.fit(rows, "encode")
    assert r.choose("energy").candidate == "gpu/a"
    assert r.choose("latency").candidate == "ane/b"
    rows[-1]["ms"] = float("nan")
    r.fit(rows, "encode")
    assert r.choose("latency").candidate == "gpu/a"
    with pytest.raises(RuntimeError):
        r.choose(device="ane")


def test_stable_and_qualified_fallback(tmp_path, monkeypatch):
    import asyncio
    from deep_jit.coreai import routing

    names = ["gpu/base", "ane/a", "ane/b", "cpu/base", "default/base"]
    r = Router(tmp_path, {}, names)
    r.fit(sum([rows_for(n, ms, 1) for n, ms in zip(names, (4, 1.01, 1, 5, 3))], []), "encode")
    assert r.choose().candidate == "ane/a"
    assert r.choose(device="default").candidate == "default/base"
    assert r.choose(device="cpu").candidate == "cpu/base"
    attempts = []

    class Fake:
        def __init__(self, device):
            assert device == "ane"

        async def compile(self, graph, options):
            attempts.append(graph)
            return graph, "memory"

        def require(self, kernel, *entries):
            if kernel == "a" or "missing" in entries:
                raise RuntimeError("isolated load failure")

    monkeypatch.setattr(routing, "Runtime", Fake)
    choice, *_ = asyncio.run(r.compile(lambda s: (s, {}), device="ane", required=("main",)))
    assert choice.candidate == "ane/b" and "fallback" in choice.reason
    assert attempts == ["a", "b"]
    with pytest.raises(RuntimeError, match="no loadable"):
        asyncio.run(r.compile(lambda s: (s, {}), device="ane", required=("missing",)))


def test_veto_does_not_change_device_or_replay(tmp_path, monkeypatch):
    import asyncio
    from deep_jit.coreai import routing

    names = ["ane/main", "ane/extra", "cpu/base"]
    r = Router(tmp_path, {}, names)
    r.fit(sum([rows_for(n, ms, 1) for n, ms in zip(names, (1, 2, 3))], []), "encode")
    attempts = []

    class Fake:
        def __init__(self, device):
            assert device == "ane"

        async def compile(self, graph, options):
            attempts.append(graph)
            return graph, "memory"

    monkeypatch.setattr(routing, "Runtime", Fake)
    choice, *_ = asyncio.run(r.compile(lambda s: (s, {}), device="ane", eligible={"ane/extra"}))
    assert choice.candidate == "ane/extra" and "validation" in choice.reason
    with pytest.raises(RuntimeError, match="no loadable"):
        asyncio.run(r.compile(lambda s: (s, {}), device="ane", eligible={"cpu/base"}))
    assert attempts == ["extra"]
