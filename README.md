# offline-frame-fixer

Find and repair dropped frames, and re-sync AI plates to their source shot, fully offline on a
**Dell Pro Precision GB10** driven by **Perplexity Portable Computer** with the local PPLX 27B model.
No cloud, no upload: the footage never leaves the box.

The everyday flow is two steps on one video:

```bash
frame-fixer check ~/shots/sh010_restyle.mp4   # 1. find bad frames: report + green/red timeline, no video written
frame-fixer fix   ~/shots/sh010_restyle.mp4   # 2. rebuild them with RIFE, then before/after in the same viewer
```

Both save next to the video in `sh010_restyle_frame-fixer/` and open the viewer. Add `--source ~/shots/sh010_src.mov`
to both to check an AI plate frame by frame against its original. Underneath are two engines:

| Command | What it does |
|---|---|
| `frame-fixer repair CLIP` | Finds dropped frames in a camera clip (timestamp gaps, frozen repeats, motion jumps) and rebuilds the missing ones with RIFE interpolation. |
| `frame-fixer plate-sync SOURCE PLATE` | Checks an **AI plate** (restyle, neural render, AI cleanup) frame by frame against the source shot, flags frames that do not line up 1:1 (missing, duplicated, shifted) by timecode, and writes a re-synced plate that matches the source frame for frame. |

Every frame the tool makes is **synthetic** and is listed by frame number and timecode, so nothing invented
reaches the cut unreviewed.

It is the sibling of [offline-dit](https://github.com/balderasmx2/offline-dit): the DIT only *flags* dropped
frames on set; this tool *repairs* them in post.

## Why AI plate sync

AI restyles and neural renders often come back with the right length but the wrong frames: a frame
dropped here, one repeated there, the whole plate a couple of frames late. Laid over the source in comp,
it slips and the comp breaks. Checking that by eye is slow, and a pixel difference is useless because the
plate is *meant* to look different.

`plate-sync` compares **structure, not color**: every frame becomes a small map of where its edges are, after
local contrast normalisation, so a new palette, texture or lighting does not matter. A dynamic-programming
alignment then finds which source frame each plate frame was made from, under the rule that time only
moves forward. From that mapping it reports:

- source frames **missing** from the plate (head, middle, tail), with source timecode
- plate frames that **repeat** a source frame
- **drift**: where the plate runs ahead of or behind the source, and by how many frames
- plate frames that barely match the source structure (possibly hallucinated or broken)

The fixed plate keeps the best plate frame for each source frame, drops repeats, and fills the gaps with
RIFE, so it lines up 1:1 with the source and carries the source timecode.

## Compare viewer

Each run writes `viewer/index.html`, an offline page (no server) to show the result:

- wipe slider, difference and 50/50 modes between any two tracks: source, plate as delivered, fixed plate
  (or original and fixed clip for `repair`)
- **Source edges** overlay: the source's edges drawn over any plate, so you see the delivered plate slip and the
  fixed plate lock in
- a timeline with every flag; click to jump, step frame by frame, and a SYNTHETIC badge on made frames

## Local UI

```bash
frame-fixer ui --clip ~/shots/sh010_restyle.mp4                                # one video
frame-fixer ui --clip ~/shots/sh010_restyle.mp4 --source ~/shots/sh010_src.mov # AI plate vs its source
```

Opens `http://127.0.0.1:8765` (this machine only). Drop or browse **one video** and press **Check**: in a few
seconds a frame timeline under the picture shows every frame green, and the frozen, repeated or skipped ones
in red. **Fix** rebuilds the red frames with RIFE; the same timeline then compares original and fixed, with a
*Bad frames only* switch that steps through just the repaired frames side by side.

On its own a video can only show what is visibly wrong inside it: frozen repeats, timestamp gaps, and jumps
where the image moved two or three times its normal step (the count of skipped frames is an estimate, and
rebuilding them is an opt-in because it changes the clip length). Add the **source shot** (optional field) and
an AI plate is checked frame by frame against the original instead: exact missing, duplicated and shifted frames,
including at the head and tail, and a fixed plate that is 1:1 with the source.

The command starts the server in the background and returns, so Perplexity can open it for you, and replaces an
outdated server after an update. Dropped files are copied into `~/frame-fixer-runs/`, where every run's outputs
also go.

## Install on the GB10

```bash
git clone https://github.com/balderasmx2/offline-frame-fixer ~/offline-frame-fixer
bash ~/offline-frame-fixer/scripts/install_gb10.sh
```

This makes a venv, installs PyTorch for ARM64 with CUDA, downloads Practical-RIFE v4.25 into
`~/Practical-RIFE`, and runs `frame-fixer doctor`, which reports the GPU, whether RIFE loaded, and the
time per 1080p frame. If RIFE cannot load, the tool falls back to OpenCV DIS optical-flow interpolation and
says so in every report (`interpolation.detail`).

## Use with Perplexity (local)

1. Perplexity app, Plugins, Add custom, Import from GitHub:
   `https://github.com/balderasmx2/offline-frame-fixer/tree/main/perplexity-plugin`
2. Start a new chat, pick **PPLX 27B** in the model selector, and check it says *You're working locally*.
3. Add the footage folder with the chat's folder chip (so the tool can write next to the clips).
4. Name the skill and give the command. This is the prompt used on the GB10 (PPLX 27B, finished in 20 s,
   0.00 credits, 361 local tokens):

   > Use the frame-fixer skill. Run exactly this one command and give me the url it prints:
   > `~/offline-frame-fixer/.venv/bin/frame-fixer ui --no-open --source ~/ff-demo/source.mov --plate ~/ff-demo/plate_ai.mp4`

   For a report instead of the page, ask it to run `frame-fixer plate-sync SOURCE PLATE` and explain the result.

   Check, then Fix, on one video (name the skill and the path in both prompts):

   > Use the frame-fixer skill to check ~/ff-demo/dropped.mkv

   > Use the frame-fixer skill to fix ~/ff-demo/dropped.mkv

   A bare "now fix it" once made the local model write its own Farneback repair instead of running the tool, so
   the skill now forbids that, and naming the skill and path keeps it on the single `fix` command. Results always
   land in `<video>_frame-fixer/`; any other folder means the tool was not used.

The skill only runs the one command and explains the JSON it prints. Local models improvise when given long
instructions (an early test spent 10 minutes re-checking a restyle by pixels), so all the logic lives in the
tool and the skill forbids the agent's own analysis.

Gotchas seen on the GB10: run `git pull && .venv/bin/pip install -e .` after updating; the venv must hold a
real python binary (`--copies`, done by the installer) or Perplexity's sandbox refuses to run it; re-import the
plugin after skill changes and start a new chat.

## Outputs

Written next to the input (`<name>_fixed/` or `<plate>_synced/`), or to `-o FOLDER`:

| File | |
|---|---|
| `*_fixed.mov` / `*_synced.mov` | repaired clip or re-synced plate, ProRes 422 HQ, constant frame rate, source timecode (`--codec h264` or `ffv1` also). The synced plate keeps the plate's resolution; `--size source` scales it to the source's. |
| `report.json` | everything the command printed |
| `synthetic_frames.csv` | every synthetic span: frames, timecode in/out, reason, method, which input frames it came from |
| `frame_map.csv` | plate-sync only: plate frame → source frame, source timecode, match score |
| `viewer/` | the compare page and its frames |

## How `repair` decides

| Flag | Meaning | Action |
|---|---|---|
| `gap` | container timestamps jump by more than one frame | inserts interpolated frames; clip is constant frame rate again |
| `freeze` | a frame repeats the one before while the shot is moving | replaces the copies with interpolated frames |
| `jump` | the image moves 2x or more its normal step in one frame (global optical flow), with no timestamp gap | **flagged** by default: the lost count is an estimate and inserting frames changes length and sound sync; `--fill-jumps` rebuilds them |

Locked-off shots with no motion are never called freezes. Pan judder is out of scope.

## Try it without footage

```bash
python scripts/make_demo.py demo
frame-fixer repair demo/dropped.mkv
frame-fixer plate-sync demo/source.mov demo/plate_ai.mp4
```

`make_demo.py` writes a 24 fps pan, a fake AI restyle of it that starts 2 frames late, drops 3 frames,
repeats one twice and ends 3 frames early, and a clip with a 2-frame freeze and a 3-frame gap.
`tests/` checks that every one of those is found at the right timecode and nothing else is.

## Limits

- Plate sync assumes the plate is the same shot and framing as the source and that time only moves forward
  (no reordered frames). Different frame rates are reported and the fixed plate is written at the source rate.
- In stretches with almost no motion, which source frame a plate frame came from is ambiguous; that does not
  change the picture, only the frame map.
- Interpolation is only as good as the motion allows: fast occlusions in a long gap can smear. That is why
  every synthetic frame is listed for review.

## Credits

- Frame interpolation: [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) by hzwer (MIT), downloaded at
  install time, not bundled. Huang et al., *Real-Time Intermediate Flow Estimation for Video Frame
  Interpolation*, ECCV 2022.
- Fallback flow: OpenCV DIS optical flow.

License: Apache-2.0.
