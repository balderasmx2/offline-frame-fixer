"""ffmpeg/ffprobe helpers: probe, stream frames in, write frames out."""

from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import numpy as np


def _ffprobe(args: list[str]) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", *args], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip() or "ffprobe failed")
    return json.loads(out.stdout or "{}")


def probe(path: str | Path) -> dict:
    """Width, height, fps, frame count and start timecode of the first video stream."""
    d = _ffprobe(["-show_format", "-show_streams", "-select_streams", "v:0", str(path)])
    streams = d.get("streams") or []
    if not streams:
        raise RuntimeError(f"no video stream in {path}")
    v = streams[0]
    rate = v.get("r_frame_rate") or v.get("avg_frame_rate") or "24/1"
    fps = Fraction(rate) if Fraction(rate) > 0 else Fraction(24)
    tags = {k.lower(): val for k, val in (d.get("format", {}).get("tags") or {}).items()}
    tags.update({k.lower(): val for k, val in (v.get("tags") or {}).items()})
    return {
        "path": str(path),
        "width": int(v["width"]),
        "height": int(v["height"]),
        "fps": fps,
        "fps_label": f"{float(fps):.3f}".rstrip("0").rstrip("."),
        "codec": v.get("codec_name", ""),
        "timecode": tags.get("timecode", ""),
        "duration": float(d.get("format", {}).get("duration", 0) or 0),
    }


def frame_times(path: str | Path) -> list[float]:
    """Presentation time (seconds) of every decoded video frame, in order."""
    d = _ffprobe(["-select_streams", "v:0", "-show_entries", "frame=pts_time,best_effort_timestamp_time", str(path)])
    out = []
    for f in d.get("frames", []):
        t = f.get("pts_time") or f.get("best_effort_timestamp_time")
        out.append(float(t) if t not in (None, "N/A") else float("nan"))
    return out


def read_frames(path: str | Path, width: int | None = None, height: int | None = None,
                gray: bool = False) -> Iterator[np.ndarray]:
    """Yield every decoded frame as uint8 (H, W, 3) RGB, or (H, W) if gray.

    Frames are passed through untouched (no frame-rate conversion), so a dropped or duplicated frame
    in the file stays dropped or duplicated here.
    """
    info = probe(path)
    w, h = info["width"], info["height"]
    vf = []
    if width and height:
        vf.append(f"scale={width}:{height}:flags=area")
        w, h = width, height
    pix = "gray" if gray else "rgb24"
    ch = 1 if gray else 3
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough"]
    if vf:
        cmd += ["-vf", ",".join(vf)]
    cmd += ["-f", "rawvideo", "-pix_fmt", pix, "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    size = w * h * ch
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            a = np.frombuffer(buf, np.uint8)
            yield a.reshape(h, w) if gray else a.reshape(h, w, 3)
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


CODECS = {
    "prores": ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le", "-vendor", "apl0"],
    "h264": ["-c:v", "libx264", "-crf", "12", "-preset", "medium", "-pix_fmt", "yuv420p"],
    "ffv1": ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "yuv444p"],
}


class Writer:
    """Pipe RGB frames into ffmpeg at a fixed frame rate (constant frame rate, 1 frame in = 1 frame out)."""

    def __init__(self, path: str | Path, width: int, height: int, fps: Fraction, codec: str = "prores",
                 timecode: str = ""):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
               "-r", f"{fps.numerator}/{fps.denominator}", "-i", "-", *CODECS[codec], "-fps_mode", "cfr"]
        if timecode:
            cmd += ["-timecode", timecode]
        cmd.append(str(self.path))
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.count = 0

    def write(self, frame: np.ndarray) -> None:
        self.proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        self.count += 1

    def close(self) -> None:
        self.proc.stdin.close()
        err = self.proc.stderr.read().decode(errors="replace")
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed writing {self.path}: {err.strip()}")
