"""Frame interpolation backends. Every synthetic frame the tool makes comes from here.

* ``rife``  Practical-RIFE v4.x (hzwer, MIT) through PyTorch, on the GB10's GPU when CUDA is available.
            Point ``--rife-dir`` (or ``FRAME_FIXER_RIFE_DIR``) at a folder that holds ``train_log/``
            with the model's ``RIFE_HDv3.py`` and ``flownet.pkl`` (see scripts/get_rife.sh).
* ``flow``  OpenCV DIS optical flow, bidirectional warp and blend. CPU only, no download, always works.
            Lower quality on large motion and occlusions; used as the fallback.

``auto`` tries RIFE and falls back to flow, and the report says which one ran.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np


class FlowInterpolator:
    name = "flow"
    detail = "OpenCV DIS optical flow (fallback)"

    def __init__(self, work_width: int = 960):
        self.work_width = work_width
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self._cache: tuple | None = None

    def _flows(self, a: np.ndarray, b: np.ndarray):
        key = (id(a), id(b))
        if self._cache and self._cache[0] == key:
            return self._cache[1]
        h, w = a.shape[:2]
        s = min(1.0, self.work_width / w)
        sw, sh = max(8, int(w * s)), max(8, int(h * s))
        ga = cv2.cvtColor(cv2.resize(a, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        gb = cv2.cvtColor(cv2.resize(b, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        f01 = self.dis.calc(ga, gb, None)
        f10 = self.dis.calc(gb, ga, None)
        up = lambda f: cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR) / s
        res = (up(f01), up(f10))
        self._cache = (key, res)
        return res

    def __call__(self, a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
        h, w = a.shape[:2]
        f01, f10 = self._flows(a, b)
        # flow from the intermediate frame back to each end (Super SloMo approximation)
        ft0 = -(1 - t) * t * f01 + t * t * f10
        ft1 = (1 - t) * (1 - t) * f01 - t * (1 - t) * f10
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        wa = cv2.remap(a, gx + ft0[..., 0], gy + ft0[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        wb = cv2.remap(b, gx + ft1[..., 0], gy + ft1[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out = (1 - t) * wa.astype(np.float32) + t * wb.astype(np.float32)
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)


class RifeInterpolator:
    name = "rife"

    def __init__(self, rife_dir: str | Path, scale: float = 1.0):
        import torch  # noqa: F401  (imported here so the flow path never needs torch)

        rife_dir = Path(rife_dir).expanduser().resolve()
        if not (rife_dir / "train_log" / "flownet.pkl").exists():
            raise FileNotFoundError(f"no train_log/flownet.pkl under {rife_dir} (run scripts/get_rife.sh)")
        sys.path.insert(0, str(rife_dir))
        import torch
        torch.set_grad_enabled(False)
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cudnn.enabled = True
            torch.backends.cudnn.benchmark = True
        from train_log.RIFE_HDv3 import Model  # type: ignore

        self.model = Model()
        self.model.load_model(str(rife_dir / "train_log"), -1)
        self.model.eval()
        self.model.device()
        self.scale = scale
        ver = getattr(self.model, "version", "")
        self.detail = f"Practical-RIFE {ver} on {self.device.type.upper()}".replace("  ", " ")

    def _tensor(self, img: np.ndarray, ph: int, pw: int):
        t = self.torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).to(self.device)
        t = t.float().unsqueeze(0) / 255.0
        return self.torch.nn.functional.pad(t, (0, pw, 0, ph))

    def __call__(self, a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
        h, w = a.shape[:2]
        m = max(128, int(128 / self.scale))
        ph, pw = (m - h % m) % m, (m - w % m) % m
        i0, i1 = self._tensor(a, ph, pw), self._tensor(b, ph, pw)
        out = self.model.inference(i0, i1, float(t), self.scale)
        out = (out[0] * 255.0).clamp(0, 255).byte().cpu().numpy().transpose(1, 2, 0)
        return out[:h, :w].copy()


def default_rife_dir() -> str:
    """~/Practical-RIFE, or next to the repo (sandboxed agents may run with another HOME)."""
    repo_parent = Path(__file__).resolve().parents[2]
    for c in (Path.home() / "Practical-RIFE", repo_parent / "Practical-RIFE"):
        if (c / "train_log").is_dir():
            return str(c)
    return str(Path.home() / "Practical-RIFE")


def make(backend: str = "auto", rife_dir: str | None = None) -> tuple[object, list[str]]:
    """Return (interpolator, notes). Notes explain any fallback, for the report."""
    notes: list[str] = []
    rife_dir = rife_dir or os.environ.get("FRAME_FIXER_RIFE_DIR") or default_rife_dir()
    if backend in ("auto", "rife"):
        try:
            return RifeInterpolator(rife_dir), notes
        except Exception as e:  # noqa: BLE001
            if backend == "rife":
                raise
            notes.append(f"RIFE not available ({type(e).__name__}: {e}); used optical-flow fallback")
    return FlowInterpolator(), notes
