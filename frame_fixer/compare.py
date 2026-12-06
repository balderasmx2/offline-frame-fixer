"""Write the before/after viewer: an offline HTML page plus JPEG frames (opens from disk, no server)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .video import probe, read_frames

VIEW_W = 960


def _jpegs(video: str | Path, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-map", "0:v:0", "-fps_mode", "passthrough",
                    "-vf", f"scale={VIEW_W}:-2:flags=bicubic", "-q:v", "4", "-start_number", "0",
                    str(out_dir / "%06d.jpg")], check=True)
    return len(list(out_dir.glob("*.jpg")))


def _edges(video: str | Path, out_dir: Path) -> None:
    """Source edges as transparent PNGs, to lay over a plate and see if it lines up."""
    out_dir.mkdir(parents=True, exist_ok=True)
    info = probe(video)
    h = int(round(info["height"] * VIEW_W / info["width"] / 2) * 2)
    for k, g in enumerate(read_frames(video, VIEW_W, h, gray=True)):
        e = cv2.Canny(cv2.GaussianBlur(g, (0, 0), 1.4), 40, 110)
        e = cv2.dilate(e, np.ones((2, 2), np.uint8))
        rgba = np.zeros((h, VIEW_W, 4), np.uint8)
        rgba[..., 1] = 255
        rgba[..., 2] = 120
        rgba[..., 3] = e
        cv2.imwrite(str(out_dir / f"{k:06d}.png"), rgba)


def build(out_dir: Path, title: str, fps: float, tracks: dict[str, str | Path], positions: list[dict],
          marks: list[dict], edges_from: str | Path | None = None, summary: list[str] | None = None,
          mode: str = "plate", before: str = "plate") -> Path:
    """tracks: name -> video; positions[p][name] = frame index of that track shown at timeline position p."""
    view = out_dir / "viewer"
    for old in ("fixed",):  # a Check after a Fix must not show stale repaired frames
        if old not in tracks and (view / old).exists():
            import shutil
            shutil.rmtree(view / old)
    counts = {name: _jpegs(path, view / name) for name, path in tracks.items()}
    if edges_from:
        _edges(edges_from, view / "edges")
        counts["edges"] = len(list((view / "edges").glob("*.png")))
    data = {"title": title, "fps": fps, "tracks": list(tracks), "counts": counts, "positions": positions,
            "marks": marks, "edges": bool(edges_from), "summary": summary or [], "mode": mode, "before": before,
            "fixed": "fixed" in tracks}
    (view / "data.js").write_text("window.FF_DATA = " + json.dumps(data) + ";\n")
    page = view / "index.html"
    page.write_text((Path(__file__).parent / "viewer.html").read_text())
    return page
