"""Portable plan selection. All statistics are per completed invocation."""
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import tempfile

from . import Runtime, canonical


GOALS = ("latency", "energy", "balanced")


def cost(ms, mj, goal):
    if goal == "latency":
        return ms
    if mj is None or not math.isfinite(mj) or mj <= 0:
        return None
    return mj if goal == "energy" else ms * mj


def valid(rows, phase):
    group = sorted((r for r in rows if r["phase"] == phase), key=lambda r: r["round"])
    if len(group) < 3 or [r["round"] for r in group] != list(range(len(group))):
        return []
    if any(not (0 <= r["max_error"] < .005 and 0 < r["ms"] < math.inf) for r in group):
        return []
    return group


def scores(rows, phase, goal, steps=0):
    a = valid(rows, "prefill" if steps else phase)
    b = valid(rows, "decode") if steps else a
    if not a or len(a) != len(b):
        return []
    values = []
    for x, y in zip(a, b):
        mj = None if x["mj"] is None or y["mj"] is None else x["mj"] + steps * y["mj"]
        score = cost(x["ms"] + steps * y["ms"], mj, goal)
        if score is None:
            return []
        values.append(score)
    return values


def rank(rows, candidates, phase, goal, steps=0):
    table = {}
    for c in candidates:
        samples = scores([r for r in rows if r["candidate"] == c], phase, goal, steps)
        if samples:
            table[c] = dict(median=median(samples), low=min(samples), high=max(samples))
    return table


def winner(table, baseline):
    best = min(table, key=lambda x: table[x]["median"])
    if baseline in table and baseline != best:
        base, new = table[baseline], table[best]
        delta = (base["median"] - new["median"]) / base["median"]
        if delta < .03 or new["high"] >= base["low"]:
            return baseline, f"retain baseline: {best} gain {delta:.2%}, close or overlapping ranges"
    return best, "minimum median cost"


def request_energy_winner(rows, phase, table, best, reason):
    """Resolve uncertain energy rankings using paired complete requests.

    A large speedup over the baseline says nothing about whether *two*
    fast paths can be distinguished. Require evidence before paying a
    clear latency penalty for a small, inconsistent energy advantage.
    """
    samples = {c: valid([r for r in rows if r["candidate"] == c], phase) for c in table}
    leader = samples[best]
    alternatives = {}
    for candidate, group in samples.items():
        if candidate == best or len(group) != len(leader):
            continue
        # A tie-break can only move to a consistently faster peer with
        # no worse observed peak energy. Keep an unambiguous energy win.
        if (max(r["ms"] for r in group) >= min(r["ms"] for r in leader)
                or table[candidate]["high"] > table[best]["high"]):
            continue
        gaps = [peer["mj"] - first["mj"] for peer, first in zip(group, leader)]
        center = median(gaps)
        mad = median(abs(g - center) for g in gaps)
        delta = table[candidate]["median"] - table[best]["median"]
        # A difference of medians can have the opposite sign to the
        # median of paired differences (for example during load drift).
        if delta <= .03 * table[best]["median"] or (min(gaps) <= 0 and center <= mad):
            alternatives[candidate] = (table[candidate]["high"], table[candidate]["median"],
                                       f"uncertain energy vs {best}, gap {delta:.2f} mJ, "
                                       f"paired median {center:.2f} ± MAD {mad:.2f} mJ, "
                                       "faster with no higher peak")
    if not alternatives:
        return best, reason
    selected = min(alternatives, key=lambda c: alternatives[c][:2])
    return selected, alternatives[selected][2]


@dataclass(frozen=True)
class Choice:
    candidate: str
    reason: str
    calibrated: bool

    @property
    def device(self):
        return self.candidate.split("/", 1)[0]

    @property
    def variant(self):
        return self.candidate.split("/", 1)[1]


class Router:
    """Candidate IDs are 'preference/variant'. First candidate is the safe baseline."""
    VERSION = 2

    def __init__(self, directory, context, candidates):
        self.candidates = tuple(candidates)
        if not self.candidates or any(not c.startswith(("ane/", "gpu/")) or not c[4:] for c in self.candidates):
            raise ValueError("use ane/name or gpu/name")
        self.key = canonical(dict(version=self.VERSION, context=context, candidates=self.candidates))
        self.path = Path(directory) / (hashlib.sha256(self.key.encode()).hexdigest() + ".json")
        self._runtimes = {}

    def fit(self, rows, phase, steps=0, failed=()):
        """Estimate from isolated phases, confirm on separately timed full requests."""
        rows = list(rows)
        failed = set(failed)
        # A forced preference still has to pass numerical validation and
        # provide complete timing windows. Missing power only excludes it
        # from energy-dependent objectives.
        for candidate in self.candidates:
            samples = [r for r in rows if r["candidate"] == candidate]
            if not scores(samples, phase, "latency") or (steps and not scores(samples, phase, "latency", steps)):
                failed.add(candidate)
        plans = {}
        for device in ("auto", "gpu", "ane"):
            allowed = [c for c in self.candidates if c not in failed and
                       (device == "auto" or c.startswith(device + "/"))]
            for goal in GOALS:
                table = rank(rows, allowed, phase, goal)
                estimates = rank(rows, allowed, phase, goal, steps) if steps else {}
                if steps:
                    table = {k: v for k, v in table.items() if k in estimates}
                if not table:
                    continue
                estimate = min(estimates, key=lambda k: estimates[k]["median"]) if estimates else None
                selected, reason = winner(table, allowed[0])
                if (self.VERSION >= 2 and steps and goal == "energy"
                        and selected == min(table, key=lambda c: table[c]["median"])):
                    selected, reason = request_energy_winner(rows, phase, table, selected, reason)
                plans[device + "/" + goal] = dict(candidate=selected, reason=reason,
                    measured=table, estimated=estimates, predicted=estimate)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False) as out:
            json.dump(dict(key=self.key, plans=plans, failed=sorted(failed)), out, allow_nan=False)
        os.replace(out.name, self.path)
        return plans

    def choose(self, goal="latency", device="auto"):
        if goal not in GOALS or device not in ("ane", "gpu", "auto"):
            raise ValueError("invalid device or goal")
        try:
            data = json.loads(self.path.read_text())
            if data["key"] != self.key:
                raise ValueError("stale plan")
            plans, failed = data["plans"], data["failed"]
            if not isinstance(plans, dict) or not isinstance(failed, list):
                raise ValueError("invalid plan")
        except (OSError, ValueError, KeyError, TypeError):
            plans, failed = {}, []
        allowed = [c for c in self.candidates if c not in failed and
                   (device == "auto" or c.startswith(device + "/"))]
        if not allowed:
            raise RuntimeError(f"no usable candidate for {device}")
        for objective in (goal, "latency"):
            entry = plans.get(device + "/" + objective)
            if isinstance(entry, dict) and entry.get("candidate") in allowed and isinstance(entry.get("reason"), str):
                reason = "plan: " + entry["reason"]
                if objective != goal:
                    reason = "uncalibrated power, latency fallback; " + reason
                return Choice(entry["candidate"], reason, objective == goal)
        return Choice(allowed[0], "uncalibrated baseline; run calibration", False)

    async def compile(self, factory, *, goal="latency", device="auto", **runtime_options):
        """Select once per request. Factory receives a variant and returns (Graph, options)."""
        choice = self.choose(goal, device)
        key = (choice.device, canonical(runtime_options))
        if key not in self._runtimes:
            self._runtimes[key] = Runtime(device=choice.device, **runtime_options)
        jit = self._runtimes[key]
        graph, options = factory(choice.variant)
        kernel, origin = await jit.compile(graph, options=options)
        return choice, jit, kernel, origin
