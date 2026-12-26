"""Dual-view telemetry display and video writer."""

from __future__ import annotations

import functools
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .protocol import HudStatus, RobotObservation

INK = "#0c121c"
WHITE = "#f1f5fa"
MUTED = "#a0b0c5"
LINE = "#263448"
GREEN = "#55e6b1"
AMBER = "#ffca74"


@functools.lru_cache(maxsize=12)
def _font(size: int, bold: bool = False):
    for name in (("DejaVuSans-Bold.ttf", "arialbd.ttf") if bold else ("DejaVuSans.ttf", "arial.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _clean(text: str) -> str:
    return " ".join("".join(c if c.isprintable() else " " for c in text[:1024]).split())


def _fit(text: str, font, width: int) -> str:
    if font.getlength(text) <= width:
        return text
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if font.getlength(text[:mid] + "…") <= width:
            low = mid
        else:
            high = mid - 1
    return text[:low].rstrip() + "…"


class DualViewRecorder:
    """Stream MP4 or buffer indexed GIF frames. The actual file is available as path."""

    def __init__(self, path: str | Path, instruction: str, max_steps: int, fps: int = 20,
                 *, live: bool = False, label: str = "LIBERO"):
        self.path = Path(path)
        if self.path.suffix.lower() not in (".mp4", ".gif"):
            raise ValueError("Choose a .mp4 or .gif output")
        if min(max_steps, fps) < 1:
            raise ValueError("Step budget and frame rate must be positive")
        self.instruction = _clean(instruction)
        self.label = _clean(label)
        self.max_steps = max_steps
        self.fps = fps
        self._frames: list[Image.Image] = []
        self._writer = None
        self._window = None
        self._live = live
        self._closed = False

    def render_frame(self, obs: RobotObservation, hud: HudStatus, elapsed_s: float,
                     latency_ms: float, success: bool = False) -> Image.Image:
        frame = Image.new("RGB", (800, 608), INK)
        draw = ImageDraw.Draw(frame)
        small, body, strong = _font(12, True), _font(16), _font(17, True)
        planning = hud.mode == "S2_PLAN"
        accent = AMBER if planning else GREEN
        badge = "SYSTEM 2 · PLANNING" if planning else "SYSTEM 1 · AUTONOMOUS"
        draw.rectangle((16, 18, 20, 29), fill=accent)
        brand = "COM · COUNT ON ME"
        draw.text((30, 24), brand, font=small, fill=WHITE, anchor="lm")
        label_x = max(192, 30 + round(small.getlength(brand)) + 24)
        draw.text((label_x, 24), _fit(self.label, small, 512 - label_x),
                  font=small, fill=MUTED, anchor="lm")
        draw.rounded_rectangle((538, 9, 783, 39), 15, fill="#382d20" if planning else "#10322f")
        draw.ellipse((553, 21, 559, 27), fill=accent)
        draw.text((671, 24), badge, font=_font(14, True), fill=accent, anchor="mm")

        title = _font(20, True)
        if title.getlength(self.instruction) <= 768:
            draw.text((16, 62), self.instruction, font=title, fill=WHITE, anchor="lm")
        else:
            cut = len(_fit(self.instruction, strong, 768)) - 1
            split = self.instruction.rfind(" ", 0, cut + 1)
            cut = split if split > 0 else cut
            draw.text((16, 52), self.instruction[:cut], font=strong, fill=WHITE, anchor="lm")
            draw.text((16, 74), _fit(self.instruction[cut:].strip(), strong, 768),
                      font=strong, fill=WHITE, anchor="lm")
        for x, view, rgb in ((12, "01   AGENTVIEW", obs.agentview_rgb),
                             (404, "02   WRIST", obs.wrist_rgb)):
            draw.text((x + 4, 98), view, font=small, fill=MUTED, anchor="lm")
            camera = Image.fromarray(rgb).resize((384, 384), Image.Resampling.BICUBIC)
            frame.paste(camera, (x, 112))
        if success:
            draw.rounded_rectangle((320, 456, 480, 487), 6, fill=GREEN)
            draw.text((400, 472), "SUCCESS", font=strong, fill=INK, anchor="mm")

        draw.rectangle((12, 504, 787, 507), fill=LINE)
        progress = round(776 * min(1, obs.step / self.max_steps))
        if progress:
            draw.rectangle((12, 504, 11 + progress, 507), fill=GREEN if success else accent)
        metrics = (
            (16, "STEP", f"{obs.step} / {self.max_steps}"),
            (249, "ELAPSED", f"{elapsed_s:.1f} s"),
            (427, "API LATENCY", f"{latency_ms:.1f} ms"),
            (657, "S2 CALLS", str(hud.s2_calls)),
        )
        for x, key, value in metrics:
            draw.text((x, 527), key, font=small, fill=MUTED, anchor="lm")
            draw.text((x, 550), value, font=strong, fill=WHITE, anchor="lm")
        draw.line((16, 569, 783, 569), fill=LINE)
        draw.text((16, 588), "PHASE", font=small, fill=accent, anchor="lm")
        draw.text((87, 588), _fit(_clean(hud.phase), body, 697), font=body, fill=WHITE, anchor="lm")
        return frame

    def _open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.suffix.lower() == ".mp4":
            try:
                import imageio.v2 as imageio
                import imageio_ffmpeg

                if not shutil.which(imageio_ffmpeg.get_ffmpeg_exe()):
                    raise RuntimeError("FFmpeg unavailable")
                self._writer = imageio.get_writer(
                    str(self.path), format="FFMPEG", fps=self.fps, codec="libx264", quality=8
                )
            except (ImportError, RuntimeError, OSError):
                self.path = self.path.with_suffix(".gif")

    def _preview(self, frame: Image.Image) -> None:
        try:
            import tkinter as tk
            from PIL import ImageTk
        except ImportError:
            raise RuntimeError("Live preview requires Tk. Omit --live for headless runs.") from None
        try:
            if self._window is None:
                self._window = tk.Tk()
                self._window.title("COM · Count on Me")
                self._window.protocol("WM_DELETE_WINDOW", self._dismiss)
                self._panel = tk.Label(self._window, borderwidth=0)
                self._panel.pack()
            self._photo = ImageTk.PhotoImage(frame, master=self._window)
            self._panel.configure(image=self._photo)
            self._window.update()
        except tk.TclError:
            raise RuntimeError("No live display available. Omit --live for headless runs.") from None

    def _dismiss(self) -> None:
        self._live = False
        if self._window is not None:
            self._window.destroy()
            self._window = None

    def record(self, obs: RobotObservation, hud: HudStatus, elapsed_s: float,
               latency_ms: float, success: bool = False) -> None:
        if self._closed:
            raise RuntimeError("Recorder already closed")
        frame = self.render_frame(obs, hud, elapsed_s, latency_ms, success)
        if self._live:
            self._preview(frame)
        if self._writer is None and not self._frames:
            self._open()
        if self._writer is not None:
            self._writer.append_data(np.asarray(frame))
        else:
            # Reserve one palette entry for transparent, unchanged pixels between frames.
            self._frames.append(frame.quantize(colors=255, method=Image.Quantize.FASTOCTREE))

    def close(self) -> Path:
        if not self._closed:
            self._closed = True
            self._dismiss()
            if self._writer is not None:
                self._writer.close()
            elif self._frames:
                self._frames[0].save(
                    self.path, save_all=True, append_images=self._frames[1:],
                    duration=round(1000 / self.fps), loop=0, optimize=True,
                )
                self._frames.clear()
        return self.path

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        self.close()
