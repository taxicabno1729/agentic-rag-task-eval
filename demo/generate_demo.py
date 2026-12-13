#!/usr/bin/env python3
"""
ASCII video demo of the agentic RAG evaluation harness.
Shows CLI commands and benchmark results in a terminal-style animation.
"""

import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ── Config ────────────────────────────────────────────────────────────
W, H = 640, 360
FPS = 24
DURATION = 12  # seconds
FFMPEG = "ffmpeg"
OUTPUT = Path(__file__).parent / "rag_demo.mp4"

# ── Character palette ─────────────────────────────────────────────────
DENSITY = " .:-=+*#%@"
SYMBOLS = "·∙⋅∘○●◉◎⊙⊚⊛⊕⊗⊘⊙"
BRAILLE = "⠁⠂⠄⡀⢀⠠⠐⠈⠉⠋⠛⠓⠒⠲⠢⠖⠦⠤⠥⠨⠩⠪⠫⠬⠭⠮⠯⠰⠱⠲⠳⠴⠵⠶⠷⠸⠹⠺⠻⠼⠽⠾⠿"
BLOCKS = " ░▒▓█"
# ── Color palette (OKLAB-ish) ─────────────────────────────────────────
PALETTE = [
    (0, 255, 128),   # neon green
    (0, 200, 255),   # cyan
    (255, 100, 0),   # orange
    (180, 0, 255),   # purple
    (255, 50, 100),  # pink
    (50, 255, 200),  # mint
    (255, 200, 0),   # yellow
    (100, 150, 255), # blue
]

# ── Scene definitions ────────────────────────────────────────────────
SCENES = [
    # (start, end, scene_fn, palette_idx, gamma)
    (0.0,  2.5, "intro",       0, 0.75),
    (2.5,  5.0, "benchmark",   1, 0.75),
    (5.0,  7.5, "interactive", 2, 0.75),
    (7.5, 10.0, "metrics",     3, 0.75),
    (10.0, 12.0, "outro",      4, 0.75),
]

# ── Font ─────────────────────────────────────────────────────────────
FONT_PATHS = [
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Monaco.dfont",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
]

def load_font(size=12):
    for p in FONT_PATHS:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()

# ── Tonemap ──────────────────────────────────────────────────────────
def tonemap(canvas, gamma=0.75):
    f = canvas.astype(np.float32)
    lo, hi = np.percentile(f[::4, ::4], [1, 99.5])
    if hi - lo < 10:
        hi = lo + 10
    f = np.clip((f - lo) / (hi - lo), 0, 1) ** gamma
    return (f * 255).astype(np.uint8)

# ── Shader chain ─────────────────────────────────────────────────────
class ShaderChain:
    def __init__(self):
        self.steps = []

    def add(self, fn):
        self.steps.append(fn)

    def apply(self, canvas):
        for fn in self.steps:
            canvas = fn(canvas)
        return canvas

# ── Feedback buffer ──────────────────────────────────────────────────
class FeedbackBuffer:
    def __init__(self, decay=0.85):
        self.decay = decay
        self.buffer = None

    def update(self, frame):
        if self.buffer is None:
            self.buffer = frame.copy()
        else:
            self.buffer = (self.buffer * self.decay + frame * (1 - self.decay)).astype(np.uint8)
        return self.buffer.copy()

# ── Render functions ─────────────────────────────────────────────────
def render_text(draw, text, x, y, font, fill=(255,255,255)):
    """Render text with monospace font."""
    draw.text((x, y), text, font=font, fill=fill)

def render_progress_bar(draw, x, y, w, h, progress, color=(0,255,128)):
    """Render a progress bar."""
    draw.rectangle([x, y, x+w, y+h], outline=(100,100,100), width=1)
    fill_w = int(w * progress)
    draw.rectangle([x, y, x+fill_w, y+h], fill=color)

# ── Scene functions ──────────────────────────────────────────────────
def scene_intro(t, font):
    """Intro scene: ASCII art title + subtitle."""
    canvas = Image.new("RGB", (W, H), (0,0,0))
    draw = ImageDraw.Draw(canvas)

    # ASCII art title
    title = [
        "  ___   _____ _____ __  __ _",
        " / _ \\ /  ___|_   _|  \\/  |",
        "| |_| | | |_    | | | .  . |",
        "|  _  | |  _|   | | | |\\/| |",
        "| | | | | |___ _| |_| |  | |",
        "|_| |_| |_____|_____|_|  |_|",
    ]
    colors = [(0,255,128), (0,200,255), (255,100,0), (180,0,255), (255,50,100), (50,255,200)]

    y_start = 80
    for i, line in enumerate(title):
        color = colors[i % len(colors)]
        draw.text((120, y_start + i*18), line, font=font, fill=color)

    # Subtitle
    sub = "Agentic RAG Evaluation Harness v1.0"
    draw.text((160, 220), sub, font=font, fill=(255,255,255))

    # Animated dots
    dots = "." * (int(t * 2) % 4 + 1)
    draw.text((160, 240), f"Initializing{dots}", font=font, fill=(100,255,100))

    return np.array(canvas)

def scene_benchmark(t, font):
    """Benchmark scene: show CLI command and progress."""
    canvas = Image.new("RGB", (W, H), (0,0,0))
    draw = ImageDraw.Draw(canvas)

    # Terminal prompt
    draw.text((20, 20), "$ python -m src.main --benchmark", font=font, fill=(0,255,128))

    # Progress bar
    progress = min(t / 2.0, 1.0)
    render_progress_bar(draw, 20, 50, 300, 20, progress, (0,200,255))

    # Results appearing
    results = [
        "Running agentic RAG benchmark...",
        "Groundedness rate:  100.0%",
        "Task success rate:  73.3%",
        "Avg latency:        0.00017s (170us)",
        "MRR:                1.000",
        "Refusal accuracy:   N/A (no unanswerable)",
    ]
    y = 90
    for i, line in enumerate(results):
        if i < int(progress * len(results)):
            color = (255,255,255) if i == 0 else (0,255,128)
            draw.text((20, y + i*18), line, font=font, fill=color)

    return np.array(canvas)

def scene_interactive(t, font):
    """Interactive scene: show Q&A session."""
    canvas = Image.new("RGB", (W, H), (0,0,0))
    draw = ImageDraw.Draw(canvas)

    # Terminal header
    draw.text((20, 20), "$ python -m src.main --interactive", font=font, fill=(255,100,0))

    # Q&A pairs appearing
    qa = [
        ("> What recall rate does the entity resolution system achieve?", 60),
        ("  A: Based on the provided documents...", 80),
        ("    95% recall in risk detection", 100),
        ("", 120),
        ("> How many high-risk wallets have been detected?", 140),
        ("  A: Based on the provided documents...", 160),
        ("    100M+ high-risk wallets detected", 180),
        ("", 200),
    ]

    visible = min(int(t * 2), len(qa))
    for i, (text, y) in enumerate(qa[:visible]):
        color = (0,255,128) if text.startswith(">") else (200,200,200)
        draw.text((20, y), text, font=font, fill=color)

    # Typing cursor
    if int(t * 4) % 2 == 0:
        draw.rectangle([20, 220, 24, 232], fill=(0,255,128))

    return np.array(canvas)

def scene_metrics(t, font):
    """Metrics visualization scene."""
    canvas = Image.new("RGB", (W, H), (0,0,0))
    draw = ImageDraw.Draw(canvas)

    # Title
    draw.text((20, 20), "Evaluation Metrics Dashboard", font=font, fill=(180,0,255))

    # Bar chart
    metrics = [
        ("Groundedness", 1.0, (0,255,128)),
        ("Task Success", 0.73, (0,200,255)),
        ("MRR", 1.0, (255,200,0)),
        ("Latency (log)", 0.001, (255,100,0)),
    ]

    y = 60
    for name, value, color in metrics:
        draw.text((20, y), f"{name}:", font=font, fill=(255,255,255))
        bar_w = int(200 * value)
        draw.rectangle([100, y, 100+bar_w, y+16], fill=color)
        draw.text((310, y), f"{value:.3f}" if value < 1 else f"{int(value*100)}%", font=font, fill=color)
        y += 30

    # Animated scan line
    scan_x = int((t * 50) % 300) + 100
    draw.line([(scan_x, 60), (scan_x, 200)], fill=(180,0,255), width=2)

    return np.array(canvas)

def scene_outro(t, font):
    """Outro scene: GitHub link and thanks."""
    canvas = Image.new("RGB", (W, H), (0,0,0))
    draw = ImageDraw.Draw(canvas)

    # ASCII art checkmark
    check = [
        "  /\\",
        " /  \\",
        "/    \\",
        "\\    /",
        " \\  /",
        "  \\/",
    ]
    for i, line in enumerate(check):
        draw.text((250, 80 + i*16), line, font=font, fill=(0,255,128))

    # Text
    draw.text((140, 200), "Demo Complete!", font=font, fill=(255,255,255))
    draw.text((120, 230), "github.com/taxicabno1729/agentic-rag-task-eval", font=font, fill=(0,200,255))
    draw.text((180, 260), "Built with LangGraph + FAISS + BM25", font=font, fill=(150,150,150))

    # Fade out
    alpha = max(0, 1 - t / 1.0)
    if alpha < 1:
        overlay = Image.new("RGB", (W, H), (0,0,0))
        canvas = Image.blend(canvas, overlay, alpha)

    return np.array(canvas)

# ── Scene dispatcher ─────────────────────────────────────────────────
def get_scene(t):
    for start, end, name, pal_idx, gamma in SCENES:
        if start <= t < end:
            return name, pal_idx, gamma, t - start
    return "outro", 4, 0.75, t - 10.0

# ── Main render loop ─────────────────────────────────────────────────
def render_frame(t, font, feedback, shader):
    scene_name, pal_idx, gamma, local_t = get_scene(t)

    if scene_name == "intro":
        canvas = scene_intro(local_t, font)
    elif scene_name == "benchmark":
        canvas = scene_benchmark(local_t, font)
    elif scene_name == "interactive":
        canvas = scene_interactive(local_t, font)
    elif scene_name == "metrics":
        canvas = scene_metrics(local_t, font)
    else:
        canvas = scene_outro(local_t, font)

    # Apply tonemap
    canvas = tonemap(canvas, gamma)

    # Apply feedback
    canvas = feedback.update(canvas)

    # Apply shader
    canvas = shader.apply(canvas)

    return canvas

# ── Encode ───────────────────────────────────────────────────────────
def encode_video(frames, output_path, fps=24):
    """Encode frames to MP4 using ffmpeg."""
    cmd = [
        FFMPEG, "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{W}x{H}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
        "-an",
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        str(output_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    for frame in frames:
        proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    proc.wait()

# ── Main ─────────────────────────────────────────────────────────────
def main():
    print("Generating ASCII video demo...")
    print(f"Resolution: {W}x{H}, FPS: {FPS}, Duration: {DURATION}s")

    font = load_font(12)
    feedback = FeedbackBuffer(decay=0.85)

    shader = ShaderChain()
    # Add subtle CRT effect
    def crt_effect(canvas):
        # Add scanlines
        for y in range(0, H, 2):
            canvas[y, :, :] = (canvas[y, :, :] * 0.8).astype(np.uint8)
        return canvas
    shader.add(crt_effect)

    frames = []
    total_frames = int(DURATION * FPS)

    for i in range(total_frames):
        t = i / FPS
        frame = render_frame(t, font, feedback, shader)
        frames.append(frame)

        if i % 24 == 0:
            print(f"  Rendered {i}/{total_frames} frames ({i/total_frames*100:.0f}%)")

    print(f"Encoding {len(frames)} frames to {OUTPUT}...")
    encode_video(frames, OUTPUT, FPS)
    print(f"Done! Video saved to: {OUTPUT}")
    print(f"File size: {OUTPUT.stat().st_size / 1024:.1f} KB")

if __name__ == "__main__":
    main()