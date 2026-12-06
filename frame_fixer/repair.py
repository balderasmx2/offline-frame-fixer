"""Build a repair plan (which output frame comes from where) and render it.

A plan is a list with one entry per output frame:

    {"op": "copy",   "src": i}                 original frame i, untouched
    {"op": "interp", "a": i, "b": k, "t": t}   synthetic: interpolated between input frames i and k
    {"op": "hold",   "src": i}                 synthetic: frame i repeated (no frame on one side to interpolate)

plus ``"orig"``: the input frame that sat in this slot before the fix (for the before/after viewer),
and ``"why"`` on synthetic frames.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Callable

import numpy as np

from .sync import SyncResult
from .video import Writer, probe, read_frames


def plan_from_drops(n: int, events: list[dict], fill_jumps: bool = False) -> list[dict]:
    replace: dict[int, dict] = {}
    insert_after: dict[int, list[dict]] = {}
    for e in events:
        if e["type"] == "freeze":
            a, b = e["frames"]
            lo, hi, cnt = a - 1, b + 1, b - a + 1
            for m, k in enumerate(range(a, b + 1), start=1):
                replace[k] = {"op": "interp", "a": lo, "b": hi, "t": m / (cnt + 1), "orig": k, "why": "freeze"}
        elif e["type"] == "jump" and fill_jumps:
            k, cnt = e["at_frame"] - 1, e["estimated_missing"]
            insert_after[k] = [{"op": "interp", "a": k, "b": k + 1, "t": m / (cnt + 1), "orig": k,
                                "why": "jump (estimated count)"} for m in range(1, cnt + 1)]
        elif e["type"] == "gap":
            k, cnt = e["after_frame"], e["count"]
            insert_after[k] = [{"op": "interp", "a": k, "b": k + 1, "t": m / (cnt + 1), "orig": k, "why": "gap"}
                               for m in range(1, cnt + 1)]
    plan: list[dict] = []
    for k in range(n):
        plan.append(replace.get(k, {"op": "copy", "src": k, "orig": k}))
        plan.extend(insert_after.get(k, []))
    return plan


def plan_from_sync(res: SyncResult) -> list[dict]:
    """One output frame per SOURCE frame, so the fixed plate lines up 1:1 with the source."""
    best: dict[int, int] = {}
    for i, j in enumerate(res.mapping):
        if j not in best or res.score[i] > res.score[best[j]]:
            best[j] = i
    have = sorted(best)
    plan: list[dict] = []
    P = res.n_plate
    for j in range(res.n_source):
        orig = min(j, P - 1)
        if j in best:
            plan.append({"op": "copy", "src": best[j], "orig": orig})
            continue
        lower = [x for x in have if x < j]
        upper = [x for x in have if x > j]
        if lower and upper:
            jl, ju = lower[-1], upper[0]
            plan.append({"op": "interp", "a": best[jl], "b": best[ju], "t": (j - jl) / (ju - jl), "orig": orig,
                         "why": "missing in plate"})
        else:
            near = best[lower[-1]] if lower else best[upper[0]]
            plan.append({"op": "hold", "src": near, "orig": orig,
                         "why": "missing at plate tail" if lower else "missing at plate head"})
    return plan


def needed(entry: dict) -> list[int]:
    return [entry["a"], entry["b"]] if entry["op"] == "interp" else [entry["src"]]


def render(plan: list[dict], src_path: str | Path, interp: Callable, on_frame: Callable | None = None,
           writer: Writer | None = None) -> None:
    """Stream the input once, keep only the frames the rest of the plan still needs."""
    reader = read_frames(src_path)
    cache: dict[int, np.ndarray] = {}
    nxt = 0
    suffix_min = [0] * (len(plan) + 1)
    suffix_min[-1] = 1 << 60
    for p in range(len(plan) - 1, -1, -1):
        suffix_min[p] = min(min(needed(plan[p])), suffix_min[p + 1])
    last_good: np.ndarray | None = None

    def get(i: int) -> np.ndarray:
        nonlocal nxt, last_good
        while i not in cache:
            try:
                fr = next(reader)
            except StopIteration:
                if last_good is None:
                    raise RuntimeError("input has no frames")
                return last_good
            cache[nxt] = fr
            last_good = fr
            nxt += 1
        return cache[i]

    for p, e in enumerate(plan):
        if e["op"] == "interp":
            out = interp(get(e["a"]), get(e["b"]), e["t"])
        else:
            out = get(e["src"])
        if writer:
            writer.write(out)
        if on_frame:
            on_frame(p, out)
        for k in [k for k in cache if k < suffix_min[p + 1]]:
            del cache[k]


def synthetic(plan: list[dict]) -> list[int]:
    return [p for p, e in enumerate(plan) if e["op"] != "copy"]
