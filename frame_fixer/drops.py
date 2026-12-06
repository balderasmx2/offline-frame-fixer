"""Find dropped frames inside one clip.

Three symptoms, from most to least certain:

* ``gap``     the container timestamps jump by more than one frame: frames are missing outright.
              Repair inserts interpolated frames so the clip is back to constant frame rate.
* ``freeze``  a frame repeats the previous one while the shot around it is moving: the recorder
              filled a dropped frame with a copy. Repair replaces the copies with interpolated frames.
* ``jump``    a motion spike with no timestamp gap: frames were probably dropped and the timeline
              closed up. Reported only, because the number of lost frames can only be estimated and
              inserting frames would change the clip length (and break sync with sound).

Locked-off shots with no motion are never flagged as freezes.
"""

from __future__ import annotations

import math

import numpy as np

FREEZE_DIFF = 0.35    # mean |Δluma| (0-255) below this = identical frame
MOVING = 1.2          # local motion above this = the shot is moving
JUMP_RATIO = 1.7      # motion step vs the shot's normal step around it
JUMP_MIN_FLOW = 0.5   # px at 480x270: below this the shot is too still to judge


def _local_median(m: np.ndarray, k: int, exclude: set[int], r: int = 6) -> float:
    lo, hi = max(1, k - r), min(len(m), k + r + 1)
    vals = [m[i] for i in range(lo, hi) if i != k and i not in exclude]
    return float(np.median(vals)) if vals else 0.0


def detect(motion: np.ndarray, times: list[float], fps: float, flow: np.ndarray | None = None) -> list[dict]:
    n = len(motion)
    events: list[dict] = []
    # timestamp gaps
    dt = 1.0 / fps
    gap_after: dict[int, int] = {}
    for k in range(1, min(n, len(times))):
        d = times[k] - times[k - 1]
        if math.isnan(d):
            continue
        missing = int(round(d / dt)) - 1
        if missing >= 1:
            gap_after[k - 1] = missing
            events.append({"type": "gap", "after_frame": k - 1, "count": missing,
                           "seconds": round(times[k - 1], 4)})
    # frozen repeats
    frozen = [k for k in range(1, n) if motion[k] < FREEZE_DIFF]
    frozen_set = set(frozen)
    runs: list[list[int]] = []
    for k in frozen:
        if runs and k == runs[-1][-1] + 1:
            runs[-1].append(k)
        else:
            runs.append([k])
    for run in runs:
        a, b = run[0], run[-1]
        if b + 1 >= n:
            continue  # freeze at the very end: nothing to interpolate towards
        around = _local_median(motion, a, frozen_set | set(range(a, b + 1)))
        if around >= MOVING and motion[b + 1] >= MOVING * 0.5:
            events.append({"type": "freeze", "frames": [a, b], "count": b - a + 1, "repeats_frame": a - 1,
                           "motion_around": round(around, 2)})
    # unexplained motion spikes: the image moved a multiple of its normal step in one frame
    step = flow if flow is not None else motion
    for k in range(2, n - 1):
        if k in frozen_set or (k - 1) in frozen_set or (k - 1) in gap_after:
            continue  # the step out of a freeze is the freeze's own catch-up, already handled
        med = _local_median(step, k, frozen_set)
        floor = JUMP_MIN_FLOW if flow is not None else MOVING
        if med >= floor and step[k] > JUMP_RATIO * med and (flow is not None or step[k] > 6):
            est = max(1, int(round(step[k] / med)) - 1)
            events.append({"type": "jump", "at_frame": k, "estimated_missing": est,
                           "motion": round(float(step[k]), 2), "motion_around": round(med, 2)})
    order = {"gap": "after_frame", "freeze": "frames", "jump": "at_frame"}
    events.sort(key=lambda e: e[order[e["type"]]][0] if e["type"] == "freeze" else e[order[e["type"]]])
    return events
