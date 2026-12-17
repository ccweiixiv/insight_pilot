"""Turn screencast frames from scripts/record_demo.mjs into an animated GIF.

    uv run --with pillow python scripts/demo_gif.py FRAMES_DIR OUTPUT.gif

Real time is kept except while waiting for the model, which is squeezed to a couple of
seconds with a label saying how much it was sped up. Frames are resampled to a fixed rate
so no frame is shorter than browsers will play.
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FPS = 12
WAIT_SECONDS = 2.0  # how long each model wait lasts in the GIF
PALETTE_SAMPLES = 12  # frames the shared palette is built from
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")


def output_clock(phases):
    """Return a function mapping real time to GIF time, compressing each model wait."""
    start = next(p["t"] for p in phases if p["kind"] == "start")
    waits = []
    pending = None
    for phase in phases:
        if phase["kind"] == "wait-start":
            pending = phase["t"]
        elif phase["kind"] == "wait-end" and pending is not None:
            waits.append((pending, phase["t"]))
            pending = None

    def clock(t):
        out = t - start
        for begin, end in waits:
            if t <= begin:
                break
            covered = min(t, end) - begin
            scale = min(1.0, WAIT_SECONDS / (end - begin))
            out -= covered * (1 - scale)
        return out

    return clock, waits


def label(frame, text):
    draw = ImageDraw.Draw(frame)
    font = ImageFont.truetype(str(FONT), 18) if FONT.exists() else ImageFont.load_default()
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    width, height = right - left + 28, bottom - top + 18
    x, y = frame.width - width - 24, 20
    draw.rounded_rectangle((x, y, x + width, y + height), radius=height // 2, fill=(17, 24, 39))
    draw.text((x + 14 - left, y + 9 - top), text, font=font, fill=(255, 255, 255))


def main(frames_dir: Path, output: Path):
    timeline = json.loads((frames_dir / "timeline.json").read_text())
    phases = timeline["phases"]
    start = next(p["t"] for p in phases if p["kind"] == "start")
    end = next(p["t"] for p in phases if p["kind"] == "end")
    frames = sorted((f for f in timeline["frames"] if f["t"] <= end), key=lambda f: f["t"])
    clock, waits = output_clock(phases)
    total = clock(end)

    # For each GIF tick, show the latest frame captured by then; merge repeats into one frame.
    picks = []
    index = 0
    step = 1 / FPS
    for tick in range(int(total * FPS) + 1):
        at = tick * step
        while index + 1 < len(frames) and clock(max(frames[index + 1]["t"], start)) <= at:
            index += 1
        wait = next(((b, e) for b, e in waits if clock(b) <= at < clock(e)), None)
        tag = f"Agent thinking · sped up {round((wait[1] - wait[0]) / WAIT_SECONDS)}x" if wait else None
        if picks and picks[-1][0] == index and picks[-1][1] == tag:
            picks[-1][2] += 1
        else:
            picks.append([index, tag, 1])

    def render(index, tag):
        frame = Image.open(frames_dir / frames[index]["file"]).convert("RGB")
        if tag:
            label(frame, tag)
        return frame

    # One palette for every frame: with a palette per frame, unchanged pixels get new
    # indices, so the GIF can't store just the part of the screen that changed.
    sample = picks[:: max(1, len(picks) // PALETTE_SAMPLES)]
    sample += [next(p for p in picks if p[1])] if any(p[1] for p in picks) else []
    strip = None
    for row, (index, tag, _) in enumerate(sample):
        frame = render(index, tag)
        if strip is None:
            strip = Image.new("RGB", (frame.width, frame.height * len(sample)))
        strip.paste(frame, (0, row * frame.height))
    palette = strip.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)

    images, durations = [], []
    for index, tag, ticks in picks:
        images.append(render(index, tag).quantize(palette=palette, dither=Image.Dither.NONE))
        durations.append(round(ticks * step * 1000))
    durations[-1] += 2500  # rest on the result before looping
    images[0].save(output, save_all=True, append_images=images[1:], duration=durations,
                   loop=0, optimize=True, disposal=1)
    size = output.stat().st_size / 1_000_000
    print(f"Wrote {output} ({len(images)} frames, {sum(durations) / 1000:.1f} s, {size:.1f} MB)")
    for begin, finish in waits:
        print(f"  model wait {finish - begin:.0f} s shown as {WAIT_SECONDS:.0f} s")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
