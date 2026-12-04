"""Make demo clips with known problems, so every flag the tool raises can be checked against the truth.

    python scripts/make_demo.py OUT_DIR

Writes:
  source.mov            24 fps camera pan with a moving object (the "camera original")
  plate_ai.mp4          a fake AI restyle of it (different colors and texture) with sync errors:
                        starts 2 frames late, drops source frames 30-31 and 75, repeats frame 60 twice,
                        and ends 3 frames early
  dropped.mkv           the source with recorder problems: frames 40-41 frozen (copies of 39) and
                        frames 100-102 missing (timestamp gap)
  truth.json            what was done, for tests
"""

from __future__ import annotations

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frame_fixer.video import Writer, read_frames  # noqa: E402

W, H, N, FPS = 1280, 720, 144, Fraction(24)


def world(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((H + 200, W * 2, 3), np.uint8)
    for y in range(img.shape[0]):
        img[y] = (40 + y // 8, 70 + y // 10, 110 + y // 12)
    for _ in range(140):
        x, y = int(rng.integers(0, img.shape[1])), int(rng.integers(0, img.shape[0]))
        c = tuple(int(v) for v in rng.integers(30, 255, 3))
        if rng.random() < 0.5:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(30, 220)), y + int(rng.integers(30, 220))), c, -1)
        else:
            cv2.circle(img, (x, y), int(rng.integers(15, 90)), c, -1)
    for x in range(0, img.shape[1], 160):
        cv2.line(img, (x, 0), (x, img.shape[0]), (230, 230, 230), 3)
    return img


def source_frames():
    bg = world()
    for k in range(N):
        x = int(k * 6)                      # 6 px/frame pan
        y = int(100 + 60 * np.sin(k / 20))  # slight tilt
        f = bg[y:y + H, x:x + W].copy()
        cx = int(200 + k * 7)
        cy = int(360 + 150 * np.sin(k / 9))
        cv2.circle(f, (cx, cy), 55, (250, 240, 60), -1)
        cv2.rectangle(f, (cx - 25, cy - 90), (cx + 25, cy - 60), (20, 20, 20), -1)
        cv2.putText(f, f"SRC {k:03d}", (40, 680), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        yield f


def restyle(f: np.ndarray, k: int) -> np.ndarray:
    """Pretend AI restyle: new palette, posterised paint texture, grain. Structure stays, color does not."""
    hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
    hsv[..., 0] = (hsv[..., 0].astype(int) + 70) % 180
    g = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    g = cv2.bilateralFilter(g, 9, 60, 9)
    g = (g // 48) * 48 + 20
    g = cv2.applyColorMap(cv2.cvtColor(g, cv2.COLOR_RGB2GRAY), cv2.COLORMAP_TWILIGHT_SHIFTED)
    noise = np.random.default_rng(k).normal(0, 9, g.shape)
    return np.clip(g.astype(np.float32) * 0.8 + 30 + noise, 0, 255).astype(np.uint8)


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    w = Writer(out / "source.mov", W, H, FPS, "prores", "01:00:00:00")
    frames = []
    for f in source_frames():
        w.write(f)
        frames.append(f)
    w.close()

    order = [j for j in range(2, N - 3) if j not in (30, 31, 75)]
    i60 = order.index(60)
    order = order[: i60 + 1] + [60, 60] + order[i60 + 1:]
    w = Writer(out / "plate_ai.mp4", 1024, 576, FPS, "h264")
    for j in order:
        w.write(cv2.resize(restyle(frames[j], j), (1024, 576), interpolation=cv2.INTER_AREA))
    w.close()

    # recorder problems: freeze 40-41, then frames 100-102 removed with their timestamps
    tmp = out / "_frozen.mov"
    w = Writer(tmp, W, H, FPS, "prores", "01:00:00:00")
    for k, f in enumerate(frames):
        w.write(frames[39] if k in (40, 41) else f)
    w.close()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-vf", "select='not(between(n,100,102))'",
                    "-fps_mode", "passthrough", "-c:v", "ffv1", "-timecode", "01:00:00:00",
                    str(out / "dropped.mkv")], check=True)
    tmp.unlink()
    truth = {"plate_order": order, "plate_missing": [0, 1, 30, 31, 75, N - 3, N - 2, N - 1],
             "plate_duplicates_of": [60, 60], "freeze": [40, 41], "gap_after": 99, "gap_count": 3, "frames": N}
    (out / "truth.json").write_text(json.dumps(truth))
    print(json.dumps({"ok": True, "out": str(out)}))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "demo"))
