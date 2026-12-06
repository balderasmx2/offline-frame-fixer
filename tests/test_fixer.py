import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_demo as md  # noqa: E402

from frame_fixer import drops, structure, sync  # noqa: E402
from frame_fixer.cli import main  # noqa: E402
from frame_fixer.timecode import Clock, frames_to_tc, tc_to_frames  # noqa: E402
from frame_fixer.video import read_frames  # noqa: E402


def sigs(frames):
    return np.stack([structure.signature(cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (192, 108),
                                                    interpolation=cv2.INTER_AREA)) for f in frames])


@pytest.fixture(scope="session")
def src():
    return list(md.source_frames())


@pytest.fixture(scope="session")
def demo(tmp_path_factory):
    d = tmp_path_factory.mktemp("demo")
    md.main(d)
    return d


def jittered(f, k, rng):
    g = md.restyle(f, k)
    m = np.float32([[1, 0, rng.normal(0, 3)], [0, 1, rng.normal(0, 3)]])
    g = cv2.warpAffine(g, m, (g.shape[1], g.shape[0]), borderMode=cv2.BORDER_REFLECT)
    return cv2.GaussianBlur(g, (0, 0), 1.5)


def test_timecode():
    assert frames_to_tc(tc_to_frames("01:00:00:00", Fraction(24)) + 30, Fraction(24)) == "01:00:01:06"
    df = Fraction(30000, 1001)
    for tc in ("00:00:59;29", "00:01:00;02", "00:10:00;00", "01:23:45;12"):
        assert frames_to_tc(tc_to_frames(tc, df), df, True) == tc
    assert Clock(Fraction(24), "01:00:00:00").tc(75) == "01:00:03:03"


def test_in_sync_plate_is_clean(src):
    rng = np.random.default_rng(1)
    r = sync.sync(sigs([jittered(f, k, rng) for k, f in enumerate(src)]), sigs(src))
    assert r.mapping == list(range(len(src)))
    assert [e for e in r.events if e["type"] != "segment"] == []


def test_restyled_jittered_plate_errors_found(src):
    rng = np.random.default_rng(2)
    order = [j for j in range(len(src)) if j not in (50, 90, 91)]
    order.insert(20, 19)
    r = sync.sync(sigs([jittered(src[j], j, rng) for j in order]), sigs(src))
    found = [(e["type"], e.get("source_frames", e.get("source_frame"))) for e in r.events if e["type"] != "segment"]
    assert found == [("duplicate", 19), ("missing", [50, 50]), ("missing", [90, 91])]


def test_locked_off_shot_is_not_a_freeze(src):
    still = np.stack([cv2.cvtColor(src[0], cv2.COLOR_RGB2GRAY)] * 40)
    assert drops.detect(structure.motion(still), [k / 24 for k in range(40)], 24) == []


def test_repair_cli(demo, tmp_path, capsys):
    assert main(["repair", str(demo / "dropped.mkv"), "-o", str(tmp_path), "--interp", "flow"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["frames_in"] == 141 and r["frames_out"] == 144
    assert [(e["type"], e.get("frames", e.get("after_frame"))) for e in r["events"]] == [("freeze", [40, 41]),
                                                                                       ("gap", 99)]
    assert [(s["first_frame"], s["last_frame"]) for s in r["synthetic_spans"]] == [(40, 41), (100, 102)]
    fixed = list(read_frames(r["outputs"]["fixed_clip"]))
    truth = list(read_frames(demo / "source.mov"))
    assert len(fixed) == 144
    for k in (40, 41, 100, 101, 102):
        assert cv2.PSNR(truth[k], fixed[k]) > 26          # interpolated, close to the real frame
    assert cv2.PSNR(truth[10], fixed[10]) > 40            # untouched frames stay untouched
    assert Path(r["outputs"]["viewer"]).exists()


def test_plate_sync_cli(demo, tmp_path, capsys):
    assert main(["plate-sync", str(demo / "source.mov"), str(demo / "plate_ai.mp4"), "-o", str(tmp_path),
                 "--interp", "flow"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["in_sync"] is False
    assert r["counts"] == {"missing": 3, "missing_head": 2, "missing_tail": 3, "duplicate": 2, "weak_match": 0}
    tcs = [p.get("source_tc") for p in r["problems"]]
    assert tcs == ["01:00:00:00-01:00:00:01", "01:00:01:06-01:00:01:07", "01:00:02:12", "01:00:03:03",
                   "01:00:05:21-01:00:05:23"]
    assert r["fix"]["frames_out"] == 144 and r["fix"]["synthetic_frames"] == 8
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=nb_read_frames",
                          "-of", "csv=p=0", r["outputs"]["fixed_plate"]], capture_output=True, text=True)
    assert out.stdout.strip() == "144"


def test_plate_sync_clean_plate_says_nothing_to_fix(demo, tmp_path, capsys):
    clean = tmp_path / "clean.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(demo / "source.mov"), "-vf", "hue=h=140:s=1.4,eq=gamma=1.4",
                    "-c:v", "libx264", "-crf", "20", str(clean)], check=True)
    assert main(["plate-sync", str(demo / "source.mov"), str(clean), "-o", str(tmp_path / "o"), "--no-viewer"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["in_sync"] is True and "fixed_plate" not in r["outputs"]


def test_plate_sync_size_source(demo, tmp_path, capsys):
    assert main(["plate-sync", str(demo / "source.mov"), str(demo / "plate_ai.mp4"), "-o", str(tmp_path),
                 "--interp", "flow", "--no-viewer", "--size", "source"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["resolution"] == {"source": "1280x720", "plate": "1024x576", "fixed": "1280x720"}
    assert "extra copies of source frame 01:00:02:12" in [p for p in r["problems"] if p["type"] == "duplicate"][0]["text"]
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                          "-of", "csv=p=0", r["outputs"]["fixed_plate"]], capture_output=True, text=True)
    assert out.stdout.strip() == "1280,720"


def test_ui_server_check(demo, tmp_path, monkeypatch):
    import threading
    import time
    import urllib.request
    from http.server import ThreadingHTTPServer

    from frame_fixer import ui

    monkeypatch.setattr(ui, "WORK", tmp_path)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), ui.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert b"offline-frame-fixer" in urllib.request.urlopen(base + "/").read()
        body = json.dumps({"mode": "plate-sync", "check_only": True, "source": str(demo / "source.mov"),
                           "plate": str(demo / "plate_ai.mp4")}).encode()
        req = urllib.request.Request(base + "/api/run", body, {"Content-Type": "application/json"})
        jid = json.loads(urllib.request.urlopen(req).read())["job"]
        for _ in range(300):
            job = json.loads(urllib.request.urlopen(f"{base}/api/job/{jid}").read())
            if job["status"] != "running":
                break
            time.sleep(0.2)
        assert job["status"] == "done"
        assert job["result"]["counts"]["duplicate"] == 2 and "fixed_plate" not in job["result"]["outputs"]
    finally:
        srv.shutdown()


def test_single_video_check_finds_skips_and_repeats(demo, tmp_path, capsys):
    """Without the source, the plate alone still shows its repeats and the steps where frames were skipped."""
    assert main(["repair", str(demo / "plate_ai.mp4"), "-o", str(tmp_path), "--check-only", "--no-viewer"]) == 0
    r = json.loads(capsys.readouterr().out)
    got = [(e["type"], e.get("at_frame", e.get("frames")), e.get("estimated_missing", e.get("count"))) for e in r["events"]]
    assert got == [("jump", 28, 2), ("freeze", [57, 58], 2), ("jump", 73, 1)]
    assert main(["repair", str(demo / "source.mov"), "-o", str(tmp_path / "s"), "--check-only", "--no-viewer"]) == 0
    assert json.loads(capsys.readouterr().out)["events"] == []


def test_check_then_fix(demo, tmp_path, capsys):
    out = tmp_path / "ff"
    assert main(["check", str(demo / "dropped.mkv"), "-o", str(out), "--no-open", "--interp", "flow"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["step"] == "check" and "fixed_clip" not in r["outputs"] and Path(r["outputs"]["viewer"]).exists()
    assert main(["fix", str(demo / "dropped.mkv"), "-o", str(out), "--no-open", "--interp", "flow"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["step"] == "fix" and r["synthetic_frames"] == 5 and Path(r["outputs"]["fixed_clip"]).exists()
