"""Showreel : démonstration technique générée d'une seule commande.

Assemble un MP4 continu qui enchaîne tous les effets avec leurs transitions,
une phase « maillage » (preuve du warp) et une phase « avant/après ».
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import render
from .config import Config
from .pipeline import Pipeline
from .writer import FrameWriter

INTRO = 2.5
OUTRO = 2.5

EFFECT_INFO = {
    "identity": ("temoin", "image d'origine, aucune deformation"),
    "bulge": ("gonflement radial", "poids (1-(r/R)^2)^2, strength 0.35"),
    "pinch": ("pincement radial", "contenu attire vers le centre, strength 0.40"),
    "swirl": ("tourbillon", "rotation 1.4 rad au centre, nulle au bord"),
    "mirror": ("miroir", "demi-visage replie sur l'axe vertical"),
    "kaleidoscope": ("kaleidoscope", "6 secteurs angulaires replies"),
    "big_eyes": ("gros yeux", "ancrage sur les yeux detectes par YuNet"),
    "big_mouth": ("grande bouche", "ancrage sur les coins de bouche YuNet"),
    "learned": ("warp appris", "champ 9x9 optimise par Adam a travers grid_sample"),
}


@dataclass
class Segment:
    """Plage de temps associée à un effet et à une phase de démonstration."""

    effect: str
    phase: str
    start: float
    end: float
    index: int
    count: int

    def contains(self, t: float) -> bool:
        return self.start <= t < self.end


def timeline(effects: list[str], per_effect: float = 3.0) -> list[Segment]:
    """Découpe chaque effet en trois phases : maillage, effet, avant/après."""
    segments: list[Segment] = []
    t = INTRO
    count = len(effects)
    for i, name in enumerate(effects, 1):
        for phase, weight in (("grid", 0.25), ("warp", 0.5), ("split", 0.25)):
            length = per_effect * weight
            segments.append(Segment(name, phase, t, t + length, i, count))
            t += length
    return segments


def segment_at(segments: list[Segment], t: float) -> Segment | None:
    """Segment actif à l'instant t (None hors des phases d'effet)."""
    for seg in segments:
        if seg.contains(t):
            return seg
    return None


def total_duration(segments: list[Segment]) -> float:
    return (segments[-1].end if segments else 0.0) + OUTRO


class KenBurns:
    """Lent zoom sur une photo : donne du mouvement au suivi sans caméra."""

    def __init__(self, img: np.ndarray, size: tuple[int, int] = (1280, 720),
                 zoom: float = 0.10):
        self.size = (int(size[0]), int(size[1]))
        self.zoom = float(zoom)
        w, h = self.size
        base_w, base_h = int(w * (1.0 + self.zoom)), int(h * (1.0 + self.zoom))
        ih, iw = img.shape[:2]
        scale = max(base_w / iw, base_h / ih)
        resized = cv2.resize(img, (max(int(iw * scale), base_w), max(int(ih * scale), base_h)),
                             interpolation=cv2.INTER_AREA)
        x0 = (resized.shape[1] - base_w) // 2
        y0 = (resized.shape[0] - base_h) // 2
        self.base = resized[y0:y0 + base_h, x0:x0 + base_w]

    def frame(self, phase: float) -> np.ndarray:
        """Frame à la position phase (0 = début du plan, 1 = fin)."""
        phase = float(min(max(phase, 0.0), 1.0))
        bh, bw = self.base.shape[:2]
        s = 1.0 + self.zoom * phase
        cw, ch = int(bw / s), int(bh / s)
        dx = int(0.25 * (bw - cw))
        dy = int(0.5 * (bh - ch))
        crop = self.base[dy:dy + ch, dx:dx + cw]
        return cv2.resize(crop, self.size, interpolation=cv2.INTER_LINEAR)


def _card(size: tuple[int, int], title: str, lines: list[str]) -> np.ndarray:
    """Carton plein écran (fond sombre dégradé + texte centré)."""
    w, h = size
    ramp = np.linspace(0.10, 0.24, h, dtype=np.float32)[:, None, None]
    frame = (np.ones((h, w, 3), np.float32) * ramp * 255.0).astype(np.uint8)
    frame[:] = (frame * np.array([1.0, 0.86, 0.72])).astype(np.uint8)
    ty = h // 2 - 40
    (tw, _), _ = cv2.getTextSize(title, render.FONT, 1.6, 3)
    render.draw_text(frame, title, ((w - tw) // 2, ty), 1.6, (255, 255, 255), 3)
    for i, line in enumerate(lines):
        (lw, _), _ = cv2.getTextSize(line, render.FONT, 0.7, 1)
        render.draw_text(frame, line, ((w - lw) // 2, ty + 60 + i * 34), 0.7,
                         render.YELLOW, 1)
    return frame


def _overlay(frame: np.ndarray, seg: Segment, size: tuple[int, int]) -> None:
    """Titre permanent + mention de phase + bandeau descriptif."""
    w, _ = size
    render.draw_text(frame, f"SnapFace - {seg.effect}", (24, 40), 0.8, render.GREEN, 2)
    hint = {"grid": "maillage de deformation", "warp": "PyTorch grid_sample",
            "split": "avant | apres"}[seg.phase]
    (tw, _), _ = cv2.getTextSize(hint, render.FONT, 0.6, 2)
    render.draw_text(frame, hint, (w - tw - 24, 40), 0.6, render.YELLOW, 2)
    name, desc = EFFECT_INFO.get(seg.effect, (seg.effect, ""))
    render.draw_banner(frame, f"{seg.index}/{seg.count} - {name}", desc)


def _draw_zones(frame: np.ndarray, effect, box) -> None:
    """Zones où l'optimiseur a demandé un agrandissement, avec le facteur obtenu."""
    for u, v, mag, sigma in getattr(effect, "zones", []):
        cx, cy = box[0] + (u + 1.0) * 0.5 * box[2], box[1] + (v + 1.0) * 0.5 * box[3]
        axes = (max(int(sigma * 0.5 * box[2]), 8), max(int(sigma * 0.5 * box[3]), 8))
        cv2.ellipse(frame, (int(cx), int(cy)), axes, 0, 0, 360, render.YELLOW, 1, cv2.LINE_AA)
        render.draw_text(frame, f"x{mag:.2f}", (int(cx) + axes[0] + 6, int(cy) + 5), 0.6,
                         render.YELLOW, 1)


def make_showreel(cfg: Config, frames: Callable[[int, float], np.ndarray],
                  out_path: Path, size: tuple[int, int] = (1280, 720),
                  fps: float = 30.0, per_effect: float = 3.0,
                  effects: list[str] | None = None) -> Path:
    """Rend le showreel complet et retourne le chemin du MP4 final."""
    pipe = Pipeline(cfg, source="image")
    segments = timeline(effects or pipe.order, per_effect)
    duration = total_duration(segments)
    n_frames = int(round(duration * fps))
    writer = FrameWriter(out_path, fps, size, export_h264=True)
    current = None
    try:
        for i in range(n_frames):
            t = i / fps
            if t < INTRO:
                writer.write(_card(size, "SnapFace",
                                   ["deformation faciale temps reel",
                                    "YuNet (ONNX) + PyTorch grid_sample",
                                    f"{pipe.device.upper()} - grille mise en cache"]))
                continue
            seg = segment_at(segments, t)
            if seg is None:
                writer.write(_card(size, "SnapFace",
                                   ["1 a 8 : changer d'effet",
                                    "d : maillage   s : avant/apres   q : quitter",
                                    "python main.py --effect bulge"]))
                continue
            if seg.effect != current:
                pipe.switch(seg.effect, t)
                current = seg.effect
            frame = frames(i, t)
            raw = frame.copy() if seg.phase == "split" else None
            out, info = pipe.process(frame, t)
            if seg.phase == "grid" and info["box"] is not None:
                grid = info["grid"]
                if grid is None:
                    grid = pipe.effect.grid_for(cfg.crop_size, cfg.crop_size, info["anchors"])
                render.draw_grid(out, grid, info["box"])
                render.draw_landmarks(out, info["anchors"], info["box"])
                render.draw_box(out, info["box"])
                if seg.effect in pipe.effects:
                    _draw_zones(out, pipe.effects[seg.effect], info["box"])
            if raw is not None:
                at = 0.5 if info["box"] is None else \
                    (info["box"][0] + info["box"][2] / 2) / out.shape[1]
                render.draw_split(out, raw, at)
            _overlay(out, seg, size)
            writer.write(out)
    finally:
        path = writer.release()
    return path
