---
name: frame-fixer
description: Repair dropped, frozen or missing frames in a video clip, or check an AI plate (restyle, neural render, AI-generated version of a shot) against its source shot frame by frame and re-sync it. Use when the user mentions dropped frames, stutter, frozen frames, frame drops, an AI plate or restyle that is out of sync, frames that do not match 1:1, or retiming a plate to its source. Do not use for pan judder, color, or judging image quality.
---

# Offline frame fixer

ONE command does the whole job. You do not inspect, cut, interpolate or encode anything yourself.

## Pick the command

Dropped or frozen frames in ONE clip:

```
~/offline-frame-fixer/.venv/bin/frame-fixer repair <CLIP>
```

An AI plate against its SOURCE shot (two files: the original first, the AI plate second):

```
~/offline-frame-fixer/.venv/bin/frame-fixer plate-sync <SOURCE> <PLATE>
```

- Use the paths exactly as the user gave them. Run the command once, nothing before it.
- If the user asks where to save, add `-o <FOLDER>`.

## Forbidden

- Do not run ffmpeg, python, or any other tool on the clips. Do not write your own report.
- Never overwrite or delete the user's files. The tool writes new files next to them.
- If the command fails or is not found, STOP. Show the exact command and error. Do not work around it.

## Then explain the JSON it printed

For `repair`:
1. Quote `verdict` word for word.
2. List each item in `events` with its `timecode`: `gap` = missing frames inserted, `freeze` = frozen copies replaced, `jump` = flagged only, not repaired.
3. `synthetic_spans`: say which frames are new (synthetic) and from which `reason`.
4. `interpolation.detail` (RIFE or the optical-flow fallback) and any `notes`.

For `plate-sync`:
1. `in_sync` (YES or NO) and quote `verdict` word for word.
2. Each item in `problems`: quote its `text`.
3. `drift`: where the plate is ahead or behind the source (`offset_frames`).
4. `fix.synthetic_frames` and `synthetic_spans` (frames the tool made, by timecode). Say that these frames should be reviewed before final.
5. `interpolation.detail` and any `notes` or `warning`.

Last, list every path in `outputs` exactly as printed, and tell the user to open `viewer` in a browser to compare source, plate and fixed plate. If `ok` is false, give the `error`. Say only what the JSON says.

## Other command (only if the user asks if RIFE or the GPU works)

`~/offline-frame-fixer/.venv/bin/frame-fixer doctor`
