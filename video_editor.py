# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["gradio>=5,<7", "faster-whisper>=1.1", "numpy", "pandas", "requests", "skia-python>=138"]
# ///
"""Small local video editor: import -> read audio -> captions and
animations that match your words -> export.

Start it with:  uv run video_editor.py
Needs FFmpeg. Qwen (through Ollama) is optional.
The original video is never changed. Results go to the "exports" folder.
"""
import json
import math
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import requests
import skia

OLLAMA_URL = "http://localhost:11434/api/chat"
QWEN_MODEL = "qwen4-cpu"
EXPORTS = Path(__file__).resolve().parent / "exports"
ANIM_COLUMNS = ["Use", "Start", "End", "Type", "Title", "Items"]
COLUMNS = ["Keep", "Start", "End", "Text"]
SILENCE = 0.7   # pauses longer than this many seconds can be cut
PADDING = 0.15  # seconds left around speech so words are not clipped
_whisper = {}


# =============== ANIMATIONS: how they look and move ===============
FPS = 30
TYPES = ["action", "steps", "list", "compare", "number"]
MOTIONS = ["pop", "grow", "shrink", "rise", "fall", "move", "spin", "shake", "pulse"]
PAPER, INK = skia.Color(255, 250, 240), skia.Color(32, 28, 40)
ACCENT, MARKER = skia.Color(232, 72, 44), skia.Color(255, 207, 74)
QUIET = skia.Color(150, 142, 150)
BOLD = skia.FontStyle.Bold()
_manager = skia.FontMgr()
_faces = {}


@dataclass
class Item:
    text: str
    emoji: str = ""
    motion: str = "pop"
    at: float = 0.0


@dataclass
class Animation:
    kind: str
    title: str
    start: float
    end: float
    items: list = field(default_factory=list)


# ---------- reading and writing the "Items" text in the table ----------
def is_emoji(char):
    return ord(char) >= 0x1F000 or unicodedata.category(char) == "So"


def parse_items(text, start, end):
    """'🌱 seed (grow) @3.2 | 💧 water @4.5' -> list of Item"""
    found = [p.strip() for p in str(text).split("|") if p.strip()][:4]
    items = []
    for i, part in enumerate(found):
        at = start + 0.3 + i * max(0, end - start - 1) / max(1, len(found))
        timed = re.search(r"@\s*(\d*\.?\d+)\s*$", part)
        if timed:
            at, part = float(timed[1]), part[:timed.start()].strip()
        motion = "pop"
        moved = re.search(r"\((\w+)\)\s*$", part)
        if moved and moved[1].lower() in MOTIONS:
            motion, part = moved[1].lower(), part[:moved.start()].strip()
        emoji = ""
        if part and is_emoji(part[0]):
            emoji, part = part[0], part[1:].lstrip("\ufe0f\u200d ").strip()
        items.append(Item(part, emoji, motion, at))
    return items


def write_items(items):
    return " | ".join(f"{i.emoji} {i.text}".strip() + f" ({i.motion}) @{i.at:.2f}"
                      for i in items)


# ---------- text ----------
def face_for(char):
    if char not in _faces:
        face = None
        names = (("Segoe UI Emoji", "Apple Color Emoji", "Noto Color Emoji")
                 if is_emoji(char) else
                 ("Segoe UI", "Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"))
        for name in names:
            test = _manager.matchFamilyStyle(
                name, skia.FontStyle.Normal() if is_emoji(char) else BOLD)
            if test and test.unicharToGlyph(ord(char)):
                face = test
                break
        _faces[char] = face or _manager.matchFamilyStyleCharacter(
            "", BOLD, ["en"], ord(char)) or skia.Typeface()
    return _faces[char]


def font_for(char, size):
    font = skia.Font(face_for(char), size)
    font.setEdging(skia.Font.Edging.kAntiAlias)
    font.setSubpixel(True)
    return font


def runs(text, size):
    """Group neighbouring letters that use the same font."""
    out = []
    for char in text:
        face = face_for(char).uniqueID()
        if out and out[-1][0] == face:
            out[-1][1] += char
        else:
            out.append([face, char])
    return [(t, font_for(t[0], size)) for _, t in out]


def text_width(text, size):
    return sum(font.measureText(t) for t, font in runs(text, size))


def draw_line(c, text, x, y, size, color, alpha=1.0, centre=False):
    if centre:
        x -= text_width(text, size) / 2
    paint = skia.Paint(AntiAlias=True, Color=color)
    paint.setAlphaf(clamp(alpha))
    for part, font in runs(text, size):
        c.drawString(part, x, y, font, paint)
        x += font.measureText(part)


def fit(text, width, size, lines=2):
    """Wrap text, making it smaller until it fits. Returns (lines, size)."""
    while True:
        out = [""]
        for word in text.split():
            trial = (out[-1] + " " + word).strip()
            if text_width(trial, size) <= width or not out[-1]:
                out[-1] = trial
            else:
                out.append(word)
        if size < 10 or (len(out) <= lines and
                         all(text_width(line, size) <= width for line in out)):
            return out[:lines], size
        size *= 0.93


# ---------- movement ----------
def clamp(v):
    return max(0.0, min(1.0, v))


def ease(t, length=0.45):
    return 1 - (1 - clamp(t / length)) ** 3


def spring(t, length=0.5):
    p = clamp(t / length) - 1
    return 1 + 2.7 * p ** 3 + 1.7 * p ** 2


def bounce(p):
    p = clamp(p)
    if p < 0.55:
        return (p / 0.55) ** 2
    if p < 0.82:
        return 1 - 0.18 * (1 - ((p - 0.685) / 0.135) ** 2)
    return 1 - 0.05 * (1 - ((p - 0.91) / 0.09) ** 2)


def pose(motion, t):
    """x shift, y shift, scale, rotation of an emoji t seconds after its word."""
    x, y, scale, turn = 0.0, 0.0, spring(t), 0.0
    if motion == "grow":
        scale = 0.25 + 0.85 * ease(t, 1.6)
    elif motion == "shrink":
        scale = 1.1 - 0.65 * ease(t - 0.3, 1.4)
    elif motion == "rise":
        scale, y = 1, 0.45 - 0.5 * ease(t, 1.4)
    elif motion == "fall":
        scale, y = 1, -0.75 + 0.75 * bounce(t / 1.0)
    elif motion == "move":
        scale, x = 1, -0.7 + 0.75 * ease(t, 1.5)
    elif motion == "spin":
        turn = 150 * max(0, t - 0.2)
    elif motion == "shake":
        turn = 11 * math.sin(t * 26) * math.exp(-1.4 * (t % 1.8))
    elif motion == "pulse":
        scale *= 1 + 0.1 * math.sin(t * 7)
    if motion in ("pop", "grow", "rise"):
        y += 0.02 * math.sin(t * 2.6)
    return x, y, max(scale, 0), turn


def draw_emoji(c, item, x, y, size, t):
    if t < 0:
        return
    dx, dy, scale, turn = pose(item.motion, t)
    c.save()
    c.translate(x + dx * size, y + dy * size)
    c.rotate(turn)
    c.scale(scale, scale)
    if item.emoji:
        font = font_for(item.emoji, size)
        glyphs = font.textToGlyphs(item.emoji)
        box = font.getBounds(glyphs)[0]
        paint = skia.Paint(AntiAlias=True, Color=INK)
        paint.setAlphaf(clamp(t / 0.15))
        c.drawString(item.emoji, -box.centerX(), -box.centerY(), font, paint)
    else:
        c.drawCircle(0, 0, size * 0.28, skia.Paint(AntiAlias=True, Color=ACCENT))
    c.restore()


# ---------- the five animations ----------
def label(c, item, x, y, width, size, t, lines=2):
    rows, size = fit(item.text, width, size, lines)
    for i, row in enumerate(rows):
        draw_line(c, row, x, y + i * size * 1.15 + (1 - ease(t)) * size * 0.4,
                  size, INK, t / 0.25, centre=True)


def arrow(c, x1, x2, y, u, t):
    p = ease(t, 0.4)
    if p <= 0:
        return
    tip = x1 + (x2 - x1) * p
    pen = skia.Paint(AntiAlias=True, Color=ACCENT, Style=skia.Paint.kStroke_Style,
                     StrokeWidth=1.5 * u, StrokeCap=skia.Paint.kRound_Cap,
                     StrokeJoin=skia.Paint.kRound_Join)
    c.drawLine(x1, y, tip, y, pen)
    head = skia.Path()
    head.moveTo(tip - 3.2 * u, y - 3.2 * u)
    head.lineTo(tip, y)
    head.lineTo(tip - 3.2 * u, y + 3.2 * u)
    c.drawPath(head, pen)


def draw_row(c, a, now, area, u, arrows=False):
    """action and steps: pictures side by side, each on its own word."""
    x0, y0, x1, y1 = area
    column = (x1 - x0) / len(a.items)
    size = min(column * 0.56, (y1 - y0) * 0.58)
    middle = y0 + (y1 - y0) * 0.40
    text_size = min(fit(i.text, column * 0.9, 8.5 * u)[1] for i in a.items)
    for i, item in enumerate(a.items):
        t, x = now - item.at, x0 + column * (i + 0.5)
        if arrows and i:
            gap = (column - size) / 2
            arrow(c, x - column / 2 - gap * 0.55, x - column / 2 + gap * 0.55,
                  middle, u, t + 0.3)
        draw_emoji(c, item, x, middle, size, t)
        if t >= 0:
            label(c, item, x, y0 + (y1 - y0) * 0.84, column * 0.92, text_size, t)


def draw_list(c, a, now, area, u):
    x0, y0, x1, y1 = area
    step = min((y1 - y0) / len(a.items), 22 * u)
    top = y0 + ((y1 - y0) - step * len(a.items)) / 2
    room = x1 - (x0 + step * 0.95) - 2 * u
    text_size = min(fit(i.text, room, 9.5 * u, 1)[1] for i in a.items)
    for i, item in enumerate(a.items):
        t = now - item.at
        if t < 0:
            continue
        middle = top + step * (i + 0.5)
        left = x0 + step * 0.95
        rows, size = fit(item.text, room, text_size, 1)
        width = max(text_width(r, size) for r in rows)
        following = a.items[i + 1].at if i + 1 < len(a.items) else 1e9
        shown = ease(t - 0.1, 0.35) * (1 - ease(now - following, 0.3))
        if shown > 0.01:  # marker stroke behind the line being spoken
            paint = skia.Paint(AntiAlias=True, Color=MARKER)
            c.drawRoundRect(skia.Rect.MakeXYWH(
                left - 1.5 * u, middle - size * 0.12,
                (width + 3 * u) * shown, size * 0.55), u, u, paint)
        draw_emoji(c, item, x0 + step * 0.42, middle, step * 0.62, t)
        draw_line(c, rows[0], left - (1 - ease(t)) * 6 * u, middle + size * 0.35,
                  size, INK, t / 0.2)


def draw_compare(c, a, now, area, u):
    x0, y0, x1, y1 = area
    centre, middle = (x0 + x1) / 2, (y0 + y1) / 2
    grown = ease(now - a.items[0].at, 0.5) * (y1 - y0) / 2
    pen = skia.Paint(AntiAlias=True, Color=QUIET, StrokeWidth=0.6 * u)
    c.drawLine(centre, middle - grown, centre, middle + grown, pen)
    draw_row(c, a, now, area, u)
    if len(a.items) > 1 and now >= a.items[1].at:
        c.save()
        c.translate(centre, middle)
        c.scale(*[spring(now - a.items[1].at)] * 2)
        c.drawCircle(0, 0, 7 * u, skia.Paint(AntiAlias=True, Color=INK))
        draw_line(c, "vs", 0, 2 * u, 6.5 * u, PAPER, centre=True)
        c.restore()


def draw_number(c, a, now, area, u):
    x0, y0, x1, y1 = area
    item = a.items[0]
    t, centre = now - item.at, (x0 + x1) / 2
    if t < 0:
        return
    found = re.search(r"\d[\d,]*(?:\.\d+)?", item.text)
    text = item.text
    if found:
        target = float(found[0].replace(",", ""))
        places = len(found[0].partition(".")[2])
        value = f"{target * ease(t, 1.1):{',' if ',' in found[0] else ''}.{places}f}"
        text = text[:found.start()] + value + text[found.end():]
    _, size = fit(item.text, (x1 - x0) * 0.95, 38 * u, 1)
    middle = (y0 + y1) / 2
    if item.emoji:
        draw_emoji(c, item, centre, y0 + (y1 - y0) * 0.22, (y1 - y0) * 0.34, t)
        middle = y0 + (y1 - y0) * 0.70
    draw_line(c, text, centre, middle + size * 0.35, size, ACCENT, t / 0.2, True)


def draw_frame(c, a, now, width, height, full):
    c.clear(skia.ColorTRANSPARENT)
    u = min(width, height) / 100
    enter, leave = ease(now - a.start, 0.35), clamp((a.end - now) / 0.22)
    paint = skia.Paint()
    paint.setAlphaf(clamp(min((now - a.start) / 0.15, leave)))
    c.saveLayer(None, paint)
    if full:
        c.clear(PAPER)
    else:
        c.translate(width / 2, height / 2 + (1 - enter) * 10 * u)
        c.scale(*[0.92 + 0.08 * enter] * 2)
        c.translate(-width / 2, -height / 2)
        c.drawRoundRect(skia.Rect.MakeXYWH(u, u, width - 2 * u, height - 2 * u),
                        6 * u, 6 * u, skia.Paint(AntiAlias=True, Color=PAPER))
    pad = 8 * u
    top = pad
    if a.title:
        rows, size = fit(a.title, width - 2 * pad, 9 * u, 2)
        for i, row in enumerate(rows):
            draw_line(c, row, pad, pad + size * (0.85 + i * 1.15), size, INK,
                      (now - a.start) / 0.3)
        top = pad + size * 1.15 * len(rows) + 2 * u
    bottom = pad + (12 * u if full else 0)  # leaves room for captions
    area = (pad, top, width - pad, height - bottom)
    if a.items:
        if a.kind == "list":
            draw_list(c, a, now, area, u)
        elif a.kind == "compare":
            draw_compare(c, a, now, area, u)
        elif a.kind == "number":
            draw_number(c, a, now, area, u)
        else:
            draw_row(c, a, now, area, u, arrows=a.kind == "steps")
    c.restore()


def render(a, width, height, full, target):
    """Write one animation as a see-through video."""
    info = skia.ImageInfo.Make(width, height, skia.kBGRA_8888_ColorType,
                               skia.kUnpremul_AlphaType)
    surface = skia.Surface(width, height)
    pixels = bytearray(width * height * 4)
    with subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgra",
             "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-", "-c:v", "qtrle",
             str(target)], stdin=subprocess.PIPE) as process:
        for n in range(max(1, round((a.end - a.start) * FPS))):
            with surface as canvas:
                draw_frame(canvas, a, a.start + n / FPS, width, height, full)
            surface.readPixels(info, pixels, width * 4, 0, 0)
            process.stdin.write(pixels)
    if process.returncode:
        raise RuntimeError("FFmpeg could not save an animation.")


# =============== THE EDITOR ===============


def run(cmd, cwd=None):
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                            encoding="utf-8", errors="replace")
    if result.returncode:
        raise gr.Error("FFmpeg failed: " + result.stderr[-600:])
    return result.stdout


def probe(video):
    """Return width, height, duration and whether the video has sound."""
    info = json.loads(run(["ffprobe", "-v", "error", "-show_streams",
                           "-show_format", "-of", "json", video]))
    streams = info["streams"]
    pictures = [s for s in streams if s["codec_type"] == "video"]
    if not pictures:
        raise gr.Error("This file has no video in it.")
    pic = pictures[0]
    width, height = pic["width"], pic["height"]
    for side in pic.get("side_data_list", []):  # phone videos are often rotated
        if abs(int(side.get("rotation", 0))) % 180 == 90:
            width, height = height, width
    has_audio = any(s["codec_type"] == "audio" for s in streams)
    return width, height, float(info["format"]["duration"]), has_audio


def load_sound(video):
    """Read the sound with FFmpeg, in the form Whisper wants (16 kHz, mono)."""
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", video, "-map", "0:a:0", "-ac", "1",
         "-ar", "16000", "-af", "aresample=async=1:first_pts=0", "-f", "s16le", "-"],
        capture_output=True)
    if result.returncode or not result.stdout:
        raise gr.Error("Could not read the sound: "
                       + result.stderr.decode("utf-8", "replace")[-400:])
    return np.frombuffer(result.stdout, np.int16).astype(np.float32) / 32768


def read_audio(video, size, language, progress=gr.Progress()):
    if not video:
        raise gr.Error("Import a video first.")
    _, _, duration, has_audio = probe(video)
    if not has_audio:
        raise gr.Error("This video has no sound, so there is nothing to caption.")
    progress(0, desc="Loading the speech model (first time downloads it)")
    if size not in _whisper:
        from faster_whisper import WhisperModel
        _whisper.clear()
        _whisper[size] = WhisperModel(size, device="cpu", compute_type="int8")
    segments, info = _whisper[size].transcribe(
        load_sound(video), language=language.strip() or None, vad_filter=True,
        word_timestamps=True)
    rows, words = [], []
    for seg in segments:
        rows.append([True, round(seg.start, 2), round(min(seg.end, duration), 2),
                     seg.text.strip()])
        words += [(w.start, w.word) for w in seg.words or []]
        progress(min(seg.end / duration, 1), desc="Listening")
    if not rows:
        raise gr.Error("No speech was found in this video.")
    return (pd.DataFrame(rows, columns=COLUMNS), words, None,
            f"Found {len(rows)} lines (language: {info.language}). "
            "Fix the text, or untick Keep to cut a line out.")


def clean_rows(table):
    rows = []
    for number, (keep, start, end, text) in enumerate(
            table[COLUMNS].itertuples(index=False), 1):
        if pd.isna(start) or pd.isna(end) or str(start).strip() == "":
            continue
        try:
            start, end = float(start), float(end)
        except ValueError:
            raise gr.Error(f"Line {number}: Start and End must be numbers.")
        if end <= start:
            raise gr.Error(f"Line {number}: End must be after Start.")
        keep = str(keep).strip().lower() in ("true", "1", "yes")
        rows.append((keep, start, end, "" if pd.isna(text) else str(text).strip()))
    if not rows:
        raise gr.Error("Press 'Read audio' first.")
    return sorted(rows, key=lambda r: r[1])


def call_qwen(system, user, schema):
    """Ask Qwen and get JSON back in exactly the given shape."""
    body = {"model": QWEN_MODEL, "stream": False, "think": "low",
            "options": {"temperature": 0}, "format": schema,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}
    try:
        reply = requests.post(OLLAMA_URL, json=body, timeout=1800)
        reply.raise_for_status()
        answer = json.loads(reply.json()["message"]["content"])
        if not isinstance(answer, dict):
            raise ValueError("not a JSON object")
        return answer
    except (requests.RequestException, ValueError, KeyError) as err:
        raise gr.Error(f"Qwen did not give a usable answer. Is Ollama running? ({err})")


ANIM_RULES = """You add simple animations to a video where someone explains something.
You get numbered transcript lines. Choose only moments where a picture helps:
about one animation for every 2 to 4 lines, never two on the same line.
Types:
- action: something happens or changes. 1 to 3 pictures that move.
- steps: things that follow each other. 2 to 4 pictures joined by arrows.
- list: 2 to 4 points or reasons.
- compare: exactly 2 things against each other.
- number: one important number. The item text is the number, for example "75%".
Every item has:
- text: 1 to 4 simple words, in the language of the speaker
- emoji: ONE common emoji that shows the thing
- motion: what the thing does: pop, grow, shrink, rise, fall, move, spin, shake, pulse
- say: the exact spoken word, copied from the lines, when the item must appear
Put the items in the order they are spoken. title is 2 to 5 words, or empty.
Use only facts from the transcript. Example for the line
"4. Rain falls on the seed and it grows into a tree":
{"animations":[{"first_line":4,"last_line":4,"type":"action","title":"How a tree starts","items":[
{"text":"Rain","emoji":"🌧","motion":"fall","say":"Rain"},
{"text":"Seed","emoji":"🌱","motion":"pop","say":"seed"},
{"text":"Tree","emoji":"🌳","motion":"grow","say":"tree"}]}]}"""

TEXT, WHOLE = {"type": "string"}, {"type": "integer"}
ANIM_SCHEMA = {"type": "object", "required": ["animations"], "properties": {
    "animations": {"type": "array", "maxItems": 6, "items": {
        "type": "object",
        "required": ["first_line", "last_line", "type", "title", "items"],
        "properties": {
            "first_line": WHOLE, "last_line": WHOLE, "title": TEXT,
            "type": {"type": "string", "enum": TYPES},
            "items": {"type": "array", "minItems": 1, "maxItems": 4, "items": {
                "type": "object", "required": ["text", "emoji", "motion", "say"],
                "properties": {"text": TEXT, "emoji": TEXT, "say": TEXT,
                               "motion": {"type": "string", "enum": MOTIONS}}}}}}}}}


def plain(word):
    return "".join(ch for ch in word.lower() if ch.isalnum())


def spoken_at(say, words, after, before):
    """The moment a word or phrase is said between two times, or None."""
    wanted = [plain(w) for w in say.split() if plain(w)]
    near = [(t, plain(w)) for t, w in words if after <= t <= before]
    for length in (len(wanted), 1):  # whole phrase first, then its first word
        for i in range(len(near) - length + 1):
            if wanted and [w for _, w in near[i:i + length]] == wanted[:length]:
                return near[i][0]
    return None


def plan_animations(table, words, progress=gr.Progress()):
    rows = clean_rows(table)
    kept = [(i, r) for i, r in enumerate(rows, 1) if r[0] and r[3]]
    groups = [kept[i:i + 14] for i in range(0, len(kept), 14)]
    found = []
    for n, group in enumerate(groups):
        progress(n / len(groups), desc=f"Qwen is planning part {n + 1} of {len(groups)}")
        lines = "\n".join(f"{i}. {r[3]}" for i, r in group)
        answer = call_qwen(ANIM_RULES, lines, ANIM_SCHEMA)
        allowed = {i for i, _ in group}
        for idea in answer.get("animations") or []:
            try:
                first, last = sorted((int(idea["first_line"]), int(idea["last_line"])))
                if first not in allowed or last not in allowed or idea["type"] not in TYPES:
                    continue
                start, end = rows[first - 1][1], rows[last - 1][2]
                items, after = [], start - 0.2
                limit = {"compare": 2, "number": 1, "action": 3}.get(idea["type"], 4)
                raw = idea["items"][:limit]
                for k, it in enumerate(raw):
                    at = spoken_at(str(it["say"]), words or [], after, end)
                    if at is None:
                        at = max(after, start + k * (end - start) / len(raw))
                    after = at + 0.05
                    emoji = next((ch for ch in str(it["emoji"]) if is_emoji(ch)), "")
                    text = re.sub(r"[|@()]", " ", str(it["text"])).strip()
                    motion = it["motion"] if it["motion"] in MOTIONS else "pop"
                    items.append(Item(text, emoji, motion, at))
                if items:
                    title = str(idea["title"]).strip()
                    found.append(Animation(idea["type"], title, start, end + 0.4, items))
            except (KeyError, TypeError, ValueError):
                continue  # skip one bad idea, keep the rest
    found.sort(key=lambda a: a.start)
    result, free = [], 0.0
    for a in found:
        if a.start >= free - 0.45:
            result.append([True, round(a.start, 2), round(a.end, 2), a.kind, a.title,
                           write_items(a.items)])
            free = a.end
    if not result:
        raise gr.Error("Qwen found no good moment for an animation. "
                       "You can add a row to the table yourself.")
    return (pd.DataFrame(result, columns=ANIM_COLUMNS),
            f"Qwen planned {len(result)} animations. Check them, then export.")


def read_animations(table, parts):
    """Turn the table into animations placed on the edited video's timeline."""
    found = []
    if table is None:
        return found
    for number, (use, start, end, kind, title, items) in enumerate(
            table[ANIM_COLUMNS].itertuples(index=False), 1):
        if str(use).strip().lower() not in ("true", "1", "yes") or pd.isna(items) \
                or not str(items).strip():
            continue
        try:
            start, end = float(start), float(end)
        except (TypeError, ValueError):
            raise gr.Error(f"Animation {number}: Start and End must be numbers.")
        kind = str(kind).strip().lower()
        if kind not in TYPES:
            raise gr.Error(f"Animation {number}: Type must be one of {', '.join(TYPES)}.")
        if end <= start:
            raise gr.Error(f"Animation {number}: End must be after Start.")
        ready = parse_items(items, start, end)
        for item in ready:
            item.at = new_time(item.at, parts)
        title = "" if pd.isna(title) else str(title).strip()
        found.append(Animation(kind, title, new_time(start, parts),
                               new_time(end, parts), ready))
    found.sort(key=lambda a: a.start)
    length = sum(e - s for s, e in parts)
    for i, a in enumerate(found):
        following = found[i + 1].start if i + 1 < len(found) else length
        # stay long enough to be read, but never over the next one
        wish = max(a.end, a.start + 2.5, max(x.at for x in a.items) + 1.6)
        a.end = min(wish, following, length)
        for k, item in enumerate(a.items):
            item.at = max(item.at, a.start + 0.25)
    return [a for a in found if a.end - a.start > 0.6]


def card_place(width, height, where):
    """x, y, width, height of the animation card inside the video."""
    if where == "Full screen":
        return 0, 0, width, height
    even = lambda v: round(v / 2) * 2
    if height >= width:
        w, h = even(width * 0.88), even(min(height * 0.34, width * 0.66))
        return (width - w) // 2, even(height * 0.07), w, h
    w, h = even(width * 0.43), even(height * 0.58)
    edge = round(width * 0.03)
    return (edge if where == "Left side" else width - w - edge), even(height * 0.1), w, h


def ask_qwen(table, request):
    rows = clean_rows(table)
    if not request.strip():
        raise gr.Error("Type what you want Qwen to cut.")
    listing = "\n".join(f"{i}. {r[3]}" for i, r in enumerate(rows, 1))
    plan = call_qwen(
        "You help edit a video. You get numbered transcript lines and a request. "
        "'remove' is the list of line numbers to cut, 'reason' is one short "
        "sentence. Cut only what is asked.",
        f"Request: {request}\n\nLines:\n{listing}",
        {"type": "object", "required": ["remove", "reason"],
         "properties": {"remove": {"type": "array", "items": WHOLE}, "reason": TEXT}})
    remove = set(plan.get("remove") or []) & set(range(1, len(rows) + 1))
    new = [[r[0] and i not in remove, r[1], r[2], r[3]]
           for i, r in enumerate(rows, 1)]
    lines = ", ".join(map(str, sorted(remove))) or "none"
    return (pd.DataFrame(new, columns=COLUMNS),
            f"Qwen unticked lines: {lines}. {plan.get('reason', '')} "
            "Check the table before you export.")


def parts_to_keep(rows, duration, cut_silence):
    cuts = [(s, e) for keep, s, e, _ in rows if not keep]
    if cut_silence:
        spoken = 0.0
        for _, start, end, _ in rows:
            if start - spoken > SILENCE:
                cuts.append((spoken + PADDING if spoken else 0.0, start - PADDING))
            spoken = max(spoken, end)
        if duration - spoken > SILENCE:
            cuts.append((spoken + PADDING, duration))
    parts, position = [], 0.0
    for start, end in sorted(cuts):
        if start - position > 0.05:
            parts.append((position, min(start, duration)))
        position = max(position, end)
    if duration - position > 0.05:
        parts.append((position, duration))
    return parts


def new_time(t, parts):
    """Where a moment of the original lands in the edited video."""
    total = 0.0
    for start, end in parts:
        if t <= start:
            break
        total += min(t, end) - start
    return total


def make_captions(rows, parts, max_words):
    """Split long lines into short captions, sharing time by text length."""
    captions = []
    for keep, start, end, text in rows:
        words = text.split()
        if not keep or not words:
            continue
        start, end = new_time(start, parts), new_time(end, parts)
        chunks = [" ".join(words[i:i + max_words])
                  for i in range(0, len(words), max_words)]
        letters = sum(map(len, chunks))
        for chunk in chunks:
            stop = start + (end - start) * len(chunk) / letters
            letters -= len(chunk)
            if stop - start > 0.01:
                captions.append((start, stop, chunk))
            start = stop
    return captions


def stamp(seconds, srt):
    units = round(seconds * (1000 if srt else 100))
    base = 1000 if srt else 100
    whole, part = divmod(units, base)
    h, m, s = whole // 3600, whole // 60 % 60, whole % 60
    return (f"{h:02}:{m:02}:{s:02},{part:03}" if srt
            else f"{h}:{m:02}:{s:02}.{part:02}")


def ass_file(captions, width, height, size):
    font = round(min(width, height) * {"Small": .045, "Medium": .06, "Large": .08}[size])
    margin = round(height * (.18 if height > width else .07))
    head = (f"[Script Info]\nScriptType: v4.00+\nPlayResX: {width}\nPlayResY: {height}\n"
            "WrapStyle: 0\n\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize, "
            "PrimaryColour, OutlineColour, BackColour, Bold, BorderStyle, Outline, "
            "Shadow, Alignment, MarginL, MarginR, MarginV\n"
            f"Style: Default,Arial,{font},&H00FFFFFF,&H00000000,&H00000000,-1,1,"
            f"{max(2, font // 14)},0,2,{width // 14},{width // 14},{margin}\n\n"
            "[Events]\nFormat: Layer, Start, End, Style, Text\n")
    safe = lambda t: t.replace("\\", "/").replace("{", "(").replace("}", ")")
    return head + "".join(
        f"Dialogue: 0,{stamp(a, False)},{stamp(b, False)},Default,{safe(t)}\n"
        for a, b, t in captions)


def export(video, table, anim_table, where, burn, cut_silence, shape, size,
           progress=gr.Progress()):
    if not video:
        raise gr.Error("Import a video first.")
    rows = clean_rows(table)
    width, height, duration, has_audio = probe(video)
    parts = parts_to_keep(rows, duration, cut_silence)
    if not parts:
        raise gr.Error("Everything is cut. Tick Keep on at least one line.")

    vertical = shape.startswith("Vertical")
    width, height = (1080, 1920) if vertical else (width // 2 * 2, height // 2 * 2)
    animations = read_animations(anim_table, parts)
    captions = make_captions(rows, parts, 4 if vertical else 8)

    folder = EXPORTS / time.strftime("%Y-%m-%d_%H-%M-%S")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "captions.srt").write_text("".join(
        f"{i}\n{stamp(a, True)} --> {stamp(b, True)}\n{t}\n\n"
        for i, (a, b, t) in enumerate(captions, 1)), encoding="utf-8")
    (folder / "captions.ass").write_text(
        ass_file(captions, width, height, size), encoding="utf-8")

    graph, joined = [], ""
    for i, (start, end) in enumerate(parts):
        graph.append(f"[0:v:0]trim={start:.3f}:{end:.3f},setpts=PTS-STARTPTS[v{i}]")
        joined += f"[v{i}]"
        if has_audio:
            graph.append(f"[0:a:0]atrim={start:.3f}:{end:.3f},asetpts=PTS-STARTPTS[a{i}]")
            joined += f"[a{i}]"
    graph.append(f"{joined}concat=n={len(parts)}:v=1:a={int(has_audio)}[v]"
                 + ("[a]" if has_audio else ""))
    look = ("crop='min(iw,ih*9/16)':'min(ih,iw*16/9)'," if vertical else "")
    look += f"scale={width}:{height},setsar=1,format=yuv420p"
    graph.append(f"[v]{look}[p0]")
    x, y, card_w, card_h = card_place(width, height, where)
    inputs = []
    for i, a in enumerate(animations):
        progress(0.1 + 0.5 * i / len(animations),
                 desc=f"Drawing animation {i + 1} of {len(animations)}")
        name = f"animation{i}.mov"
        render(a, card_w, card_h, where == "Full screen", folder / name)
        inputs += ["-i", name]
        graph.append(f"[{i + 1}:v]setpts=PTS-STARTPTS+{a.start:.3f}/TB[o{i}]")
        graph.append(f"[p{i}][o{i}]overlay={x}:{y}:eof_action=pass[p{i + 1}]")
    last = "subtitles=captions.ass" if burn and captions else "null"
    graph.append(f"[p{len(animations)}]{last},format=yuv420p[out]")
    (folder / "filter.txt").write_text(";\n".join(graph), encoding="utf-8")

    progress(0.65, desc="Making your video")
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(Path(video).resolve()),
           *inputs]
    script = ";".join(graph)  # Windows limits how long a command can be
    cmd += (["-filter_complex", script] if len(script) < 15000
            else ["-/filter_complex", "filter.txt"])
    cmd += ["-map", "[out]"]
    if has_audio:
        cmd += ["-map", "[a]", "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-movflags", "+faststart", "edited.mp4"]
    run(cmd, cwd=folder)
    for extra in ("captions.ass", "filter.txt", *inputs[1::2]):
        (folder / extra).unlink()
    result = folder / "edited.mp4"
    after = probe(str(result))[2]
    return (str(result), [str(result), str(folder / "captions.srt")],
            f"Done: {duration:.1f}s became {after:.1f}s, "
            f"{len(animations)} animations. Saved in {folder}")


with gr.Blocks(title="My video editor") as app:
    words = gr.State([])
    gr.Markdown("# My video editor\nImport → read audio → fix captions → add animations → "
                "export. "
                "Your original video is never changed.")
    with gr.Row():
        with gr.Column():
            video = gr.Video(label="1. Import a video", sources=["upload"])
            with gr.Row():
                model = gr.Dropdown(["base", "small", "medium"], value="small",
                                    label="Speech model (bigger = better, slower)")
                language = gr.Textbox(label="Language code (empty = automatic)",
                                      placeholder="en, hi, ne ...")
            read = gr.Button("2. Read audio", variant="primary")
        with gr.Column():
            result = gr.Video(label="Finished video", interactive=False)
            files = gr.Files(label="Download")
    status = gr.Textbox(label="Status", interactive=False)
    table = gr.Dataframe(headers=COLUMNS, datatype=["bool", "number", "number", "str"],
                         column_count=4, type="pandas", interactive=True, wrap=True,
                         label="3. Fix the text. Untick Keep to cut that part out.")
    with gr.Accordion("Optional: ask Qwen what to cut", open=False):
        wish = gr.Textbox(label="Request",
                          placeholder="Remove repeated sentences and mistakes")
        ask = gr.Button("Ask Qwen")
    gr.Markdown("### 4. Animations that match what you say\n"
                "Qwen writes this table. You can change anything or add rows. One item is "
                "`🌱 seed (grow) @3.2`: picture, words, movement, and the second it "
                "appears. Put `|` between items.\n\n"
                f"**Types:** {', '.join(TYPES)}. **Movements:** {', '.join(MOTIONS)}.")
    think = gr.Button("Make animations from my words (Qwen)", variant="primary")
    anim_table = gr.Dataframe(
        headers=ANIM_COLUMNS, datatype=["bool", "number", "number", "str", "str", "str"],
        column_count=6, type="pandas", interactive=True, wrap=True,
        label="Animations (times are from the original video)")
    where = gr.Radio(["Right side", "Left side", "Full screen"], value="Right side",
                     label="Where animations go (vertical videos: side means top)")
    with gr.Row():
        burn = gr.Checkbox(True, label="Put captions on the video")
        silence = gr.Checkbox(False, label="Cut long silences")
        shape = gr.Radio(["Original", "Vertical 9:16 (TikTok)"], value="Original",
                         label="Shape")
        size = gr.Radio(["Small", "Medium", "Large"], value="Medium",
                        label="Caption size")
    make = gr.Button("5. Export video", variant="primary")

    read.click(read_audio, [video, model, language], [table, words, anim_table, status])
    think.click(plan_animations, [table, words], [anim_table, status])
    ask.click(ask_qwen, [table, wish], [table, status])
    make.click(export, [video, table, anim_table, where, burn, silence, shape, size],
               [result, files, status])

if __name__ == "__main__":
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        sys.exit("FFmpeg was not found. Run: winget install -e --id Gyan.FFmpeg "
                 "and then reopen PowerShell.")
    EXPORTS.mkdir(exist_ok=True)
    app.launch(inbrowser=True, allowed_paths=[str(EXPORTS)])
