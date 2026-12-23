"""Habitacle : HUD, maillage de déformation, split avant/après."""
import cv2
import numpy as np
import torch

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN = (0, 255, 0)
YELLOW = (0, 230, 255)
DARK = (24, 24, 24)


def draw_text(img, s: str, xy: tuple, scale: float = 0.6, color=GREEN,
              thickness: int = 2) -> None:
    """Texte avec contour sombre, lisible sur fond clair comme sur fond sombre.

    Le contour est obtenu par 4 passes décalées : épaissir la police (thickness+2)
    élargirait aussi l'avance des glyphes sous OpenCV 5 et laisserait une ombre
    décalée en fin de ligne.
    """
    x, y = int(xy[0]), int(xy[1])
    for dx, dy in ((-thickness, 0), (thickness, 0), (0, -thickness), (0, thickness)):
        cv2.putText(img, s, (x + dx, y + dy), FONT, scale, DARK, thickness, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, effect: str, fps: float, device: str,
             extra: str = "") -> None:
    """Bandeau haut-gauche : effet, fps (si connus), device."""
    rate = f" - {fps:.0f} FPS" if fps > 0 else ""
    draw_text(frame, f"SnapFace - {effect}{rate} - {device.upper()}", (14, 34), 0.8)
    if extra:
        draw_text(frame, extra, (14, 64), 0.55, YELLOW)


def draw_grid(frame: np.ndarray, grid: torch.Tensor, box, step: int = 8) -> None:
    """Dessine le maillage d'échantillonnage déformé par-dessus la zone traitée."""
    x, y, w, h = box
    g = grid[0].detach().cpu().numpy()
    gh, gw = g.shape[1], g.shape[2]
    step = max(2, min(step, gh // 2))
    px = x + (g[0] + 1.0) * 0.5 * w
    py = y + (g[1] + 1.0) * 0.5 * h
    for i in range(0, gh, step):
        pts = np.stack([px[i], py[i]], axis=1).round().astype(np.int32)
        cv2.polylines(frame, [pts], False, YELLOW, 1, cv2.LINE_AA)
    for j in range(0, gw, step):
        pts = np.stack([px[:, j], py[:, j]], axis=1).round().astype(np.int32)
        cv2.polylines(frame, [pts], False, YELLOW, 1, cv2.LINE_AA)


def draw_split(frame: np.ndarray, raw: np.ndarray, at: float = 0.5) -> None:
    """Gauche : image brute. Droite : image traitée, séparées par un trait."""
    h, w = frame.shape[:2]
    mid = int(min(max(at, 0.15), 0.85) * w)
    frame[:, :mid] = raw[:, :mid]
    cv2.line(frame, (mid, 0), (mid, h), (255, 255, 255), 2, cv2.LINE_AA)
    draw_text(frame, "brut", (max(mid - 78, 10), h // 2), 0.6)
    draw_text(frame, "traite", (min(mid + 14, w - 78), h // 2), 0.6)


def draw_box(frame: np.ndarray, box, color=(0, 160, 255)) -> None:
    """Rectangle de la zone traitée."""
    x, y, w, h = (int(round(v)) for v in box)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 1, cv2.LINE_AA)


def draw_landmarks(frame: np.ndarray, anchors: dict | None, box, radius: int = 3) -> None:
    """Points de repère YuNet (yeux, nez, coins de bouche) dans la zone traitée."""
    if not anchors:
        return
    x, y, w, h = box
    for name, (u, v) in anchors.items():
        center = (int(round(x + u * w)), int(round(y + v * h)))
        color = YELLOW if name.startswith("eye") else (255, 120, 0)
        cv2.circle(frame, center, radius, color, -1, cv2.LINE_AA)


def draw_banner(frame: np.ndarray, title: str, subtitle: str = "") -> None:
    """Bandeau bas-gauche lisible sur fond clair comme sur fond sombre."""
    h, w = frame.shape[:2]
    height = 92 if subtitle else 60
    band = frame.copy()
    cv2.rectangle(band, (0, h - height), (w, h), (12, 12, 12), -1)
    cv2.addWeighted(band, 0.62, frame, 0.38, 0.0, dst=frame)
    draw_text(frame, title, (26, h - (50 if subtitle else 22)), 0.9, (255, 255, 255), 2)
    if subtitle:
        draw_text(frame, subtitle, (26, h - 20), 0.55, YELLOW, 1)

