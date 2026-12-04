"""AI plate sync: map every plate frame to the source frame it was made from.

The plate and the source are compared by structure only (see structure.py). A dynamic-programming
alignment then finds the best monotonic mapping plate frame i -> source frame j(i):

* step 1  (j(i) = j(i-1) + 1)  normal 1:1
* step 0                      the plate repeats a source frame (duplicate)
* step k>1                    the plate skipped k-1 source frames (missing)

From the path we report offset at the head, missing and duplicated frames, drift (where the plate
gets ahead of or behind the source), frames with weak structural match, and missing tail frames.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MAX_STEP = 8          # biggest jump (frames) allowed between consecutive plate frames
DUP_PENALTY = 0.10    # cost of a repeat, in units of (1 - NCC)
SKIP_PENALTY = 0.10   # cost of a skip (one or more missing source frames)
SKIP_EXTEND = 0.03    # extra cost per additional missing frame in the same skip (one gap beats two)
MAX_HEAD = 48         # the plate may start up to this many source frames late


@dataclass
class SyncResult:
    mapping: list[int]                 # plate index -> source index
    score: list[float]                 # NCC of each plate frame against its mapped source frame
    second: list[float]                # best NCC against any OTHER source frame (ambiguity check)
    n_source: int
    n_plate: int
    events: list[dict] = field(default_factory=list)


def similarity(plate_sigs: np.ndarray, source_sigs: np.ndarray) -> np.ndarray:
    return plate_sigs @ source_sigs.T   # [P, S] normalised cross-correlation


def align(sim: np.ndarray, max_head: int = MAX_HEAD) -> list[int]:
    P, S = sim.shape
    cost = 1.0 - sim
    INF = np.float32(1e9)
    acc = np.full((P, S), INF, np.float32)
    back = np.zeros((P, S), np.int16)  # step taken to arrive here
    head = min(max_head, S - 1)
    acc[0, : head + 1] = cost[0, : head + 1] + SKIP_PENALTY * 0.25 * np.arange(head + 1)
    steps = np.arange(MAX_STEP + 1)
    pen = np.where(steps == 0, DUP_PENALTY, np.where(steps == 1, 0.0, SKIP_PENALTY + SKIP_EXTEND * (steps - 2))).astype(np.float32)
    for i in range(1, P):
        prev = acc[i - 1]
        best = np.full(S, INF, np.float32)
        bstep = np.zeros(S, np.int16)
        for k in range(MAX_STEP + 1):
            cand = np.full(S, INF, np.float32)
            cand[k:] = prev[: S - k] + pen[k]
            m = cand < best
            best[m] = cand[m]
            bstep[m] = k
        acc[i] = best + cost[i]
        back[i] = bstep
    # free end: the plate may stop before the source ends (missing tail is reported)
    j = int(np.argmin(acc[P - 1]))
    path = [j]
    for i in range(P - 1, 0, -1):
        j -= int(back[i, j])
        path.append(j)
    return path[::-1]


def _runs(idx: list[int]) -> list[tuple[int, int]]:
    """Group sorted ints into inclusive (start, end) runs."""
    out: list[tuple[int, int]] = []
    for x in idx:
        if out and x == out[-1][1] + 1:
            out[-1] = (out[-1][0], x)
        else:
            out.append((x, x))
    return out


def sync(plate_sigs: np.ndarray, source_sigs: np.ndarray, weak: float | None = None) -> SyncResult:
    sim = similarity(plate_sigs, source_sigs)
    P, S = sim.shape
    mapping = align(sim)
    score = [float(sim[i, j]) for i, j in enumerate(mapping)]
    second = []
    for i, j in enumerate(mapping):
        row = sim[i].copy()
        row[max(0, j - 1): j + 2] = -1.0  # neighbours are naturally similar; ignore them
        second.append(float(row.max()) if S > 3 else -1.0)
    res = SyncResult(mapping, score, second, S, P)

    if mapping[0] > 0:
        res.events.append({"type": "missing_head", "source_frames": [0, mapping[0] - 1], "count": mapping[0],
                           "plate_frame": 0})
    for i in range(1, P):
        step = mapping[i] - mapping[i - 1]
        if step == 0:
            res.events.append({"type": "duplicate", "plate_frame": i, "source_frame": mapping[i], "count": 1})
        elif step > 1:
            res.events.append({"type": "missing", "plate_frame": i,
                               "source_frames": [mapping[i - 1] + 1, mapping[i] - 1], "count": step - 1})
    if mapping[-1] < S - 1:
        res.events.append({"type": "missing_tail", "source_frames": [mapping[-1] + 1, S - 1],
                           "count": S - 1 - mapping[-1], "plate_frame": P - 1})
    _merge_duplicates(res)

    # drift: offset (source index - plate index) changes along the clip
    offs = [j - i for i, j in enumerate(mapping)]
    start = 0
    for i in range(1, P + 1):
        if i == P or offs[i] != offs[start]:
            res.events.append({"type": "segment", "plate_frames": [start, i - 1],
                               "source_frames": [mapping[start], mapping[i - 1]], "offset": offs[start]})
            start = i

    # weak structural match: far below this clip's typical score
    s = np.array(score)
    if weak is None:
        med = float(np.median(s))
        mad = float(np.median(np.abs(s - med))) + 1e-3
        weak = min(med - 6 * mad, med * 0.6)
    for a, b in _runs([i for i in range(P) if score[i] < weak]):
        res.events.append({"type": "weak_match", "plate_frames": [a, b], "count": b - a + 1,
                           "min_score": round(float(s[a: b + 1].min()), 3), "threshold": round(float(weak), 3)})
    return res


def _merge_duplicates(res: SyncResult) -> None:
    out: list[dict] = []
    for e in res.events:
        if (e["type"] == "duplicate" and out and out[-1]["type"] == "duplicate"
                and out[-1]["source_frame"] == e["source_frame"]
                and out[-1]["plate_frame"] + out[-1]["count"] == e["plate_frame"]):
            out[-1]["count"] += 1
        else:
            out.append(dict(e))
    res.events = out
