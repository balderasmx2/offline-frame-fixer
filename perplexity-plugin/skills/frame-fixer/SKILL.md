---
name: frame-fixer
description: The Frame Fixer (offline-frame-fixer) tool and its local app/UI, installed at ~/offline-frame-fixer. Use when the user says frame fixer, Frame Fixer app, frame-fixer, or asks to repair dropped, frozen or missing frames in a video clip, or says fix it, now fix it, repair it after a frame-fixer check, or check an AI plate (restyle, neural render, AI-generated version of a shot) against its source shot frame by frame and re-sync it. Use when the user mentions dropped frames, stutter, frozen frames, frame drops, an AI plate or restyle that is out of sync, frames that do not match 1:1, or retiming a plate to its source. Do not use for pan judder, color, or judging image quality.
---

# Offline frame fixer

ONE command does the whole job. You do not inspect, cut, interpolate or encode anything yourself.

**"Fix it", "now fix it", "repair it" = run the `fix` command below on the same video you checked.**
Never write your own repair: no Python, no OpenCV, no Farneback, no ffmpeg, no frame dropping or inserting.
RIFE lives inside the tool. Never test for RIFE, torch or CUDA yourself, never install anything, and never
say RIFE is unavailable unless the tool's JSON says so in `interpolation`.

## Two steps: Check, then Fix

Step 1, when the user asks to check, analyse or find bad frames in a video:

```
~/offline-frame-fixer/.venv/bin/frame-fixer check <VIDEO>
```

Step 2, only when the user asks to fix or repair it (usually after the check):

```
~/offline-frame-fixer/.venv/bin/frame-fixer fix <VIDEO>
```

- If the user also gives the original camera shot (source) for an AI plate, add `--source <SOURCE>` to both steps.
- If the user asks to also rebuild skipped frames at jumps, add `--fill-jumps` to the fix.
- Both steps open the timeline viewer in the browser by themselves. Write nothing anywhere: the tool saves
  next to the video in `<video>_frame-fixer/`.
- Use the paths exactly as the user gave them. If the user says "fix it" without a path, use the video from the
  last `check` in this chat. Run the command once, nothing before it and nothing after it.
- The output folder is always `<video>_frame-fixer/`, made by the tool. Never make another folder (for example `repair/`).

If the user asks for the app or the page instead, run `~/offline-frame-fixer/.venv/bin/frame-fixer ui --clip <VIDEO>`
(add `--source <SOURCE>` if given) and give the `url` it printed.

Older commands still work if the user names them: `repair <CLIP>`, `plate-sync <SOURCE> <PLATE>`.

## Forbidden

- Run ONE command and answer from its JSON. Do not check, verify or re-analyze the result yourself.
- Do not run ffmpeg, ffprobe, python, or any other tool on the clips. Do not make contact sheets, crops,
  frame grabs or extra files. Do not write your own report.
- Never compare source and plate by pixels or color. An AI plate is MEANT to look different; the tool
  matches by structure (edges). Pixel similarity near zero is expected and is not a problem.
- Only talk about the files the user named. Other files in the folder (for example `dropped.mkv`) are not
  part of this job.
- Never overwrite or delete the user's files. The tool writes new files next to them.
- If the command fails or is not found, STOP. Show the exact command and error. Do not work around it.
- If `interpolation.backend` is `flow` (RIFE fallback), just report the `notes`. Do not redo the repair another way.

## Then explain the JSON it printed

After `check`: quote `verdict`, list the bad frames by timecode, and say the user can now ask to fix it.
After `fix`: quote `verdict`, list the synthetic frames, and say the viewer shows before and after
(the After view shows only the fixed video).

For `repair` (and `check`/`fix` on one video):
1. Quote `verdict` word for word.
2. List each item in `events` with its `timecode`: `gap` = missing frames inserted, `freeze` = frozen copies replaced, `jump` = flagged only, not repaired.
3. `synthetic_spans`: say which frames are new (synthetic) and from which `reason`.
4. `interpolation.detail` (RIFE or the optical-flow fallback) and any `notes`.

For `plate-sync` (and `check`/`fix` with `--source`):
1. `in_sync` (YES or NO) and quote `verdict` word for word.
2. Each item in `problems`: quote its `text`.
3. `drift`: where the plate is ahead or behind the source (`offset_frames`).
4. `fix.synthetic_frames` and `synthetic_spans` (frames the tool made, by timecode). Say that these frames should be reviewed before final.
5. `resolution`: source, plate and fixed plate sizes. If they differ, say the user can re-run with
   `--size source` to scale the fixed plate to the source size.
6. `interpolation.detail` and any `notes` or `warning`.

`match_score_median` is a structure score: 0.5 to 0.9 is normal for a restyle. Only `weak_match` items
mean a frame might be broken. If the user asks how matching works, quote `how_matched`.

Last, list every path in `outputs` exactly as printed, and tell the user to open `viewer` in a browser to compare source, plate and fixed plate. If `ok` is false, give the `error`. Say only what the JSON says.

## Other command (only if the user asks if RIFE or the GPU works)

`~/offline-frame-fixer/.venv/bin/frame-fixer doctor`
