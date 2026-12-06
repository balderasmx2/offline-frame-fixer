"""offline-frame-fixer CLI. Every command prints one JSON object on stdout (for the Perplexity skill to read).

    frame-fixer check VIDEO [--source S]    step 1: find bad frames, write nothing but a report and the viewer
    frame-fixer fix VIDEO [--source S]      step 2: rebuild them, then before/after in the viewer
    frame-fixer repair CLIP                 find dropped frames in one clip and repair them
    frame-fixer plate-sync SOURCE PLATE     check an AI plate frame-by-frame against its source and re-sync it
    frame-fixer doctor                      check ffmpeg, GPU and RIFE on this machine
    frame-fixer ui [--source S --plate P]   open the local web UI
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from . import __version__, compare, drops, interp, repair, structure, sync
from .timecode import Clock
from .video import Writer, frame_times, probe


def _out_dir(arg: str | None, clip: Path, suffix: str) -> Path:
    d = Path(arg).expanduser() if arg else clip.parent / f"{clip.stem}_{suffix}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _runs(positions: list[int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for p in positions:
        if out and p == out[-1][1] + 1:
            out[-1] = (out[-1][0], p)
        else:
            out.append((p, p))
    return out


def _status(entry: dict) -> str:
    """Per-frame state for the viewer timeline."""
    return {"copy": "good", "interp": "rebuilt", "hold": "held"}[entry["op"]]


def _write_csv(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys or ["frame"])
        w.writeheader()
        w.writerows(rows)


def _render(plan, src, info_out, fps, tc, out_path, args):
    interpolator, notes = interp.make(args.interp, args.rife_dir)
    w = Writer(out_path, info_out["width"], info_out["height"], fps, args.codec, tc)
    size = (info_out["width"], info_out["height"])

    def put(_p, frame):
        if (frame.shape[1], frame.shape[0]) != size:
            import cv2
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_LANCZOS4)
        w.write(frame)

    t0 = time.time()
    repair.render(plan, src, interpolator, on_frame=put)
    w.close()
    return {"backend": interpolator.name, "detail": interpolator.detail, "notes": notes,
            "seconds": round(time.time() - t0, 1)}


def cmd_repair(args) -> dict:
    clip = Path(args.clip).expanduser().resolve()
    info = probe(clip)
    fps = info["fps"]
    clock = Clock(fps, info["timecode"])
    _, smalls = structure.clip_signatures(clip)
    mot = structure.motion(smalls)
    times = frame_times(clip)
    events = drops.detect(mot, times, float(fps), structure.flow_motion(clip))
    for e in events:
        k = e.get("after_frame", e.get("at_frame", (e.get("frames") or [0])[0]))
        e["timecode"] = clock.tc(k)
    plan = repair.plan_from_drops(len(mot), events, fill_jumps=args.fill_jumps)
    syn = repair.synthetic(plan)
    out = _out_dir(args.out, clip, "fixed")
    result: dict = {"ok": True, "command": "repair", "clip": str(clip), "fps": info["fps_label"],
                    "timecode_start": info["timecode"], "frames_in": len(mot), "frames_out": len(plan),
                    "events": events,
                    "counts": {t: sum(e.get("count", e.get("estimated_missing", 1)) for e in events
                                       if e["type"] == t) for t in ("gap", "freeze", "jump")},
                    "synthetic_frames": len(syn), "outputs": {}}
    c = result["counts"]
    found = [f"{c['freeze']} frozen repeat(s)" if c["freeze"] else "",
             f"{c['gap']} missing frame(s) at timestamp gaps" if c["gap"] else "",
             f"~{c['jump']} frame(s) skipped at {sum(e['type'] == 'jump' for e in events)} motion jump(s)"
             if c["jump"] else ""]
    found = ", ".join(x for x in found if x)
    if not events:
        result["verdict"] = "No dropped, frozen or skipped frames found."
    elif args.check_only:
        result["verdict"] = (f"Found {found}. Fix will rebuild {len(syn)} frame(s)."
                             + ("" if args.fill_jumps or not c["jump"] else
                                " Jumps are flagged only: tick 'rebuild jumps' or add the source shot to repair them."))
    else:
        result["verdict"] = (f"Found {found}. Rebuilt {len(syn)} frame(s), each listed as synthetic."
                             + ("" if args.fill_jumps or not c["jump"] else " Jumps were flagged, not repaired."))
    rows = []
    out_clock = Clock(fps, info["timecode"])
    for a, b in _runs(syn):
        e = plan[a]
        rows.append({"first_frame": a, "last_frame": b, "count": b - a + 1, "tc_in": out_clock.tc(a),
                     "tc_out": out_clock.tc(b), "reason": e.get("why", ""), "method": "interpolated" if e["op"] == "interp" else "held",
                     "between_input_frames": f"{e.get('a', e.get('src'))}-{e.get('b', e.get('src'))}"})
    result["synthetic_spans"] = rows
    tracks = {"original": clip}
    if (syn or args.force) and not args.check_only:
        ext = ".mov" if args.codec == "prores" else (".mkv" if args.codec == "ffv1" else ".mp4")
        fixed = out / f"{clip.stem}_fixed{ext}"
        result["interpolation"] = _render(plan, clip, info, fps, info["timecode"], fixed, args)
        result["outputs"]["fixed_clip"] = str(fixed)
        tracks["fixed"] = fixed
    if not args.no_viewer:
        positions = []
        for p, e in enumerate(plan):
            d = {"original": e["orig"], "tc": out_clock.tc(p), "status": _status(e), "why": e.get("why", "")}
            if "fixed" in tracks:
                d["fixed"] = p
            positions.append(d)
        first_pos: dict[int, int] = {}
        for p, e in enumerate(plan):
            first_pos.setdefault(e["orig"], p)
        marks = [{"pos": first_pos.get(e["at_frame"], 0), "kind": "jump",
                  "label": f"motion jump, ~{e['estimated_missing']} frame(s) may be lost (flagged, not repaired)"}
                 for e in events if e["type"] == "jump" and not args.fill_jumps]
        page = compare.build(out, clip.name, float(fps), tracks, positions, marks,
                             summary=[result["verdict"]], mode="repair", before="original")
        result["outputs"]["viewer"] = str(page)
    rep = out / "report.json"
    rep.write_text(json.dumps(result, indent=2, default=str))
    _write_csv(out / "synthetic_frames.csv", rows)
    result["outputs"]["report_json"] = str(rep)
    result["outputs"]["synthetic_csv"] = str(out / "synthetic_frames.csv")
    return result


def cmd_plate_sync(args) -> dict:
    src = Path(args.source).expanduser().resolve()
    plate = Path(args.plate).expanduser().resolve()
    si, pi = probe(src), probe(plate)
    fps = si["fps"]
    clock = Clock(fps, si["timecode"])
    s_sigs, _ = structure.clip_signatures(src)
    p_sigs, _ = structure.clip_signatures(plate)
    res = sync.sync(p_sigs, s_sigs)
    S, P = res.n_source, res.n_plate

    def tc_range(r):
        return f"{clock.tc(r[0])}-{clock.tc(r[1])}" if r[0] != r[1] else clock.tc(r[0])

    problems = []
    for e in res.events:
        t = e["type"]
        if t in ("missing", "missing_head", "missing_tail"):
            e["source_tc"] = tc_range(e["source_frames"])
            where = {"missing": f"after plate frame {e['plate_frame'] - 1}", "missing_head": "at the head",
                     "missing_tail": "at the tail"}[t]
            e["text"] = f"{e['count']} source frame(s) {e['source_tc']} missing from the plate {where}"
            problems.append(e)
        elif t == "duplicate":
            e["source_tc"] = clock.tc(e["source_frame"])
            e["text"] = (f"plate frames {e['plate_frame']}-{e['plate_frame'] + e['count'] - 1} are extra copies of "
                         f"source frame {e['source_tc']} (removed in the fixed plate)" if e["count"] > 1 else
                         f"plate frame {e['plate_frame']} is an extra copy of source frame {e['source_tc']} "
                         f"(removed in the fixed plate)")
            problems.append(e)
        elif t == "weak_match":
            e["text"] = (f"plate frames {e['plate_frames'][0]}-{e['plate_frames'][1]} barely match the source "
                         f"structure (score {e['min_score']}): check for hallucinated or broken frames")
            problems.append(e)
        elif t == "segment":
            e["source_tc"] = tc_range(e["source_frames"])
    segs = [e for e in res.events if e["type"] == "segment"]
    in_sync = not any(e["type"] in ("missing", "missing_head", "missing_tail", "duplicate") for e in problems)
    counts = {k: sum(e["count"] for e in problems if e["type"] == k)
              for k in ("missing", "missing_head", "missing_tail", "duplicate", "weak_match")}
    result: dict = {
        "ok": True, "command": "plate-sync", "source": str(src), "plate": str(plate),
        "fps_source": si["fps_label"], "fps_plate": pi["fps_label"], "timecode_start": si["timecode"],
        "frames_source": S, "frames_plate": P, "in_sync": in_sync, "counts": counts,
        "drift": [{"source_tc": e["source_tc"], "plate_frames": e["plate_frames"], "offset_frames": e["offset"]}
                  for e in segs],
        "problems": [{k: v for k, v in e.items()} for e in problems],
        "match_score_median": round(sorted(res.score)[len(res.score) // 2], 3),
        "how_matched": ("Frames are matched by structure (edge maps after local contrast normalisation), not by "
                        "pixels or color, because an AI restyle is meant to look different. Pixel or color "
                        "comparisons between source and plate are expected to be near zero and say nothing about "
                        "sync. A median structure match of 0.5 to 0.9 is normal for a restyle; weak_match flags "
                        "frames far below this plate's own median."),
        "resolution": {"source": f"{si['width']}x{si['height']}", "plate": f"{pi['width']}x{pi['height']}",
                       "fixed": (f"{si['width']}x{si['height']}" if args.size == "source"
                                 else f"{pi['width']}x{pi['height']}")},
        "outputs": {},
    }
    if si["fps_label"] != pi["fps_label"]:
        result["warning"] = (f"frame rates differ (source {si['fps_label']}, plate {pi['fps_label']}); the fixed "
                             f"plate is written at the source rate")
    out = _out_dir(args.out, plate, "synced")
    plan = repair.plan_from_sync(res)
    syn = repair.synthetic(plan)
    dropped_dups = P - len({j for j in res.mapping})
    result["fix"] = {"frames_out": len(plan), "synthetic_frames": len(syn), "plate_frames_dropped": dropped_dups}
    if in_sync and not args.force:
        result["verdict"] = (f"Plate is 1:1 with the source ({P} frames, median structure match "
                             f"{result['match_score_median']}). Nothing to fix.")
    else:
        result["verdict"] = (f"Plate is NOT 1:1: {counts['missing'] + counts['missing_head'] + counts['missing_tail']} "
                             f"source frame(s) missing, {counts['duplicate']} extra duplicate plate frame(s). "
                             + (f"Fix will write {len(plan)} frames, 1:1 with the source; {len(syn)} synthetic."
                                if args.check_only else
                                f"Fixed plate has {len(plan)} frames, 1:1 with the source; {len(syn)} are synthetic."))
    rows = []
    for a, b in _runs(syn):
        e = plan[a]
        rows.append({"first_frame": a, "last_frame": b, "count": b - a + 1, "tc_in": clock.tc(a),
                     "tc_out": clock.tc(b), "reason": e.get("why", ""),
                     "method": "interpolated" if e["op"] == "interp" else "held",
                     "between_plate_frames": f"{e.get('a', e.get('src'))}-{e.get('b', e.get('src'))}"})
    result["synthetic_spans"] = rows
    if (not in_sync or args.force) and not args.check_only:
        ext = ".mov" if args.codec == "prores" else (".mkv" if args.codec == "ffv1" else ".mp4")
        fixed = out / f"{plate.stem}_synced{ext}"
        size = si if args.size == "source" else pi
        result["interpolation"] = _render(plan, plate, size, fps, si["timecode"], fixed, args)
        result["outputs"]["fixed_plate"] = str(fixed)
    if not args.no_viewer:
        tracks = {"source": src, "plate": plate}
        if "fixed_plate" in result["outputs"]:
            tracks["fixed"] = result["outputs"]["fixed_plate"]
        positions = []
        for j in range(S):
            d = {"source": j, "plate": min(j, P - 1), "edges": j, "tc": clock.tc(j), "status": _status(plan[j]),
                 "why": plan[j].get("why", "")}
            if "fixed" in tracks:
                d["fixed"] = j
            positions.append(d)
        for i, sc in enumerate(res.score):
            if any(e["type"] == "weak_match" and e["plate_frames"][0] <= i <= e["plate_frames"][1] for e in problems):
                if positions[res.mapping[i]]["status"] == "good":
                    positions[res.mapping[i]]["status"] = "weak"
        marks = [{"pos": e["source_frame"], "kind": "duplicate", "label": e["text"], "count": e["count"]}
                 for e in problems if e["type"] == "duplicate"]
        page = compare.build(out, f"{plate.name} vs {src.name}", float(fps), tracks, positions, marks,
                             edges_from=src, summary=[result["verdict"]], mode="plate", before="plate")
        result["outputs"]["viewer"] = str(page)
    mrows = [{"plate_frame": i, "source_frame": j, "source_tc": clock.tc(j), "match": round(res.score[i], 4),
              "step": (j - res.mapping[i - 1]) if i else "", } for i, j in enumerate(res.mapping)]
    _write_csv(out / "frame_map.csv", mrows)
    _write_csv(out / "synthetic_frames.csv", rows)
    rep = out / "report.json"
    rep.write_text(json.dumps(result, indent=2, default=str))
    result["outputs"].update(report_json=str(rep), frame_map_csv=str(out / "frame_map.csv"),
                             synthetic_csv=str(out / "synthetic_frames.csv"))
    rep.write_text(json.dumps(result, indent=2, default=str))
    return result


def cmd_doctor(args) -> dict:
    """Check what this machine can run: ffmpeg, torch/CUDA, RIFE weights, and time one interpolated frame."""
    import platform
    import shutil

    import numpy as np

    res: dict = {"ok": True, "command": "doctor", "machine": platform.machine(), "python": platform.python_version(),
                 "ffmpeg": bool(shutil.which("ffmpeg")), "ffprobe": bool(shutil.which("ffprobe"))}
    try:
        import torch
        res["torch"] = torch.__version__
        res["cuda"] = torch.cuda.is_available()
        if res["cuda"]:
            res["gpu"] = torch.cuda.get_device_name(0)
    except Exception as e:  # noqa: BLE001
        res["torch"] = f"not installed ({type(e).__name__})"
    h, w = 1080, 1920
    yy, xx = np.mgrid[0:h, 0:w]
    a = ((np.sin(xx / 37.0) + np.cos(yy / 23.0)) * 60 + 128).astype(np.uint8)
    a = np.dstack([a, a[::-1], a[:, ::-1]])
    b = np.roll(a, 12, axis=1)
    for name in ("rife", "flow"):
        try:
            it, _ = interp.make(name, args.rife_dir)
            it(a, b, 0.5)  # warm-up
            t0 = time.time()
            mid = it(a, b, 0.5)
            want = np.roll(a, 6, axis=1)
            err = float(np.abs(mid[:, 40:-40].astype(int) - want[:, 40:-40]).mean())
            res[name] = {"ready": True, "detail": it.detail, "seconds_per_1080p_frame": round(time.time() - t0, 3),
                         "mean_abs_error": round(err, 2)}
        except Exception as e:  # noqa: BLE001
            res[name] = {"ready": False, "error": f"{type(e).__name__}: {e}"}
    res["will_use"] = "rife" if res["rife"]["ready"] else "flow"
    return res


def _open(path: str) -> bool:
    import shutil
    import subprocess

    opener = shutil.which("xdg-open") or shutil.which("open")
    if not opener:
        return False
    try:
        subprocess.Popen([opener, path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        return True
    except OSError:
        return False


def cmd_check_or_fix(args) -> dict:
    """Two-step flow on one video. Same output folder for both steps: <video>_frame-fixer/ next to it."""
    video = Path(args.video).expanduser().resolve()
    check = args.cmd == "check"
    out = args.out or str(video.parent / f"{video.stem}_frame-fixer")
    base = dict(out=out, interp=args.interp, rife_dir=args.rife_dir, codec=args.codec, no_viewer=False,
                force=False, check_only=check)
    if args.source:
        res = cmd_plate_sync(argparse.Namespace(source=args.source, plate=str(video), size=args.size, **base))
    else:
        res = cmd_repair(argparse.Namespace(clip=str(video), fill_jumps=args.fill_jumps, **base))
    res["step"] = "check" if check else "fix"
    res["next"] = (f"Run: frame-fixer fix {video}" + (f" --source {args.source}" if args.source else "")
                   if check else "Open outputs.viewer to compare before and after.")
    viewer = res.get("outputs", {}).get("viewer")
    res["viewer_opened"] = bool(viewer and not args.no_open and _open(viewer))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="frame-fixer", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("-o", "--out", help="output folder (default: next to the input)")
        p.add_argument("--interp", choices=["auto", "rife", "flow"], default="auto")
        p.add_argument("--rife-dir", help="Practical-RIFE folder with train_log/ (default ~/Practical-RIFE)")
        p.add_argument("--codec", choices=["prores", "h264", "ffv1"], default="prores")
        p.add_argument("--no-viewer", action="store_true", help="skip the HTML compare viewer")
        p.add_argument("--force", action="store_true", help="render outputs even if nothing needs fixing")
        p.add_argument("--check-only", action="store_true", help="analyse and report only; write no video")

    for name, hlp in (("check", "step 1: find bad frames in one video (add --source for an AI plate)"),
                      ("fix", "step 2: rebuild the bad frames and show before/after")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("video")
        p.add_argument("--source", help="the camera original, to check an AI plate frame by frame against it")
        p.add_argument("--fill-jumps", action="store_true", help="also rebuild estimated skipped frames at jumps")
        p.add_argument("--size", choices=["plate", "source"], default="plate")
        p.add_argument("-o", "--out", help="output folder (default: <video>_frame-fixer next to the video)")
        p.add_argument("--interp", choices=["auto", "rife", "flow"], default="auto")
        p.add_argument("--rife-dir")
        p.add_argument("--codec", choices=["prores", "h264", "ffv1"], default="prores")
        p.add_argument("--no-open", action="store_true", help="do not open the viewer in the browser")
    p = sub.add_parser("repair", help="find and repair dropped frames in one clip")
    p.add_argument("clip")
    p.add_argument("--fill-jumps", action="store_true",
                   help="also rebuild the estimated missing frames at motion jumps (adds frames, changes length)")
    common(p)
    p = sub.add_parser("plate-sync", help="check an AI plate against its source frame by frame and re-sync it")
    p.add_argument("source")
    p.add_argument("plate")
    p.add_argument("--size", choices=["plate", "source"], default="plate",
                   help="fixed plate resolution: keep the plate's (default) or scale to the source's")
    common(p)
    p = sub.add_parser("doctor", help="check ffmpeg, GPU and RIFE on this machine")
    p.add_argument("--rife-dir")
    p = sub.add_parser("ui", help="open the local web UI (starts it in the background if needed)")
    p.add_argument("--source")
    p.add_argument("--plate")
    p.add_argument("--clip")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-open", action="store_true", help="print the URL without opening a browser")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "ui":
            from . import ui
            res = ui.launch(args)
        else:
            res = {"repair": cmd_repair, "plate-sync": cmd_plate_sync, "doctor": cmd_doctor,
                   "check": cmd_check_or_fix, "fix": cmd_check_or_fix}[args.cmd](args)
    except Exception as e:  # noqa: BLE001
        res = {"ok": False, "command": args.cmd, "error": f"{type(e).__name__}: {e}"}
    print(json.dumps(res, indent=2, default=str))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
