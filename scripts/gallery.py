"""Construit la galerie avant/après committée dans docs/media/gallery.

    ./.venv/bin/python scripts/gallery.py --image docs/media/portrait_kalpana.jpg
    ./.venv/bin/python scripts/gallery.py --image ... --video docs/media/clip_biden.mp4
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch

from snapface import render
from snapface.config import Config
from snapface.detector import FaceDetector
from snapface.effects import available_effects, get_effect
from snapface.geometry import (anchors_in_crop, crop_face, from_tensor,
                               landmarks_to_norm, paste_face, to_tensor)
from snapface.pipeline import Pipeline

LABELS = {
    "identity": "temoin (aucune deformation)",
    "bulge": "gonflement radial",
    "pinch": "pincement radial",
    "swirl": "tourbillon",
    "mirror": "miroir",
    "kaleidoscope": "kaleidoscope",
    "big_eyes": "gros yeux (landmarks)",
    "big_mouth": "grande bouche (landmarks)",
    "learned": "warp appris (optimise)",
}


def _fit_width(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= width:
        return img
    return cv2.resize(img, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)


def _face_region(frame: np.ndarray, det) -> tuple[np.ndarray, tuple, dict]:
    """Crop carré autour du visage + ancres normalisées."""
    crop, cbox = crop_face(frame, det.box, expand=0.35)
    anchors = anchors_in_crop(landmarks_to_norm(det.landmarks, det.box), det.box, cbox)
    return crop, cbox, anchors


def _render_effect(frame: np.ndarray, det, effect, crop_size: int, device: str) -> np.ndarray:
    """Applique un effet au visage détecté et le recolle (même chemin que le live)."""
    crop, cbox, anchors = _face_region(frame, det)
    tensor = to_tensor(cv2.resize(crop, (crop_size, crop_size)), device)
    warped = effect.apply(tensor, anchors)
    face = cv2.resize(from_tensor(warped), (int(cbox[2]), int(cbox[3])))
    return paste_face(frame.copy(), face, cbox, feather=15)


def _label_half(img: np.ndarray, text: str) -> None:
    render.draw_text(img, text, (16, 34), 0.8, render.GREEN, 2)


def _sheet(tiles: list[np.ndarray], cols: int) -> np.ndarray:
    tiles = [cv2.resize(t, (420, int(round(t.shape[0] * 420.0 / t.shape[1])))) for t in tiles]
    h = max(t.shape[0] for t in tiles)
    padded = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT,
                                 value=(20, 20, 20)) for t in tiles]
    while len(padded) % cols:
        padded.append(np.full_like(padded[0], 20))
    rows = [np.hstack(padded[i:i + cols]) for i in range(0, len(padded), cols)]
    return np.vstack(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="Galerie avant/après pour le README.")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="docs/media/gallery")
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--crop-size", type=int, default=256)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--video", default=None, help="Clip pour l'écran live (optionnel)")
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    frame = _fit_width(cv2.imread(args.image), args.width)
    detector = FaceDetector(0.6)
    det = detector.detect(frame)
    if det is None:
        print("Aucun visage détecté dans l'image")
        return 1

    _, cbox, _ = _face_region(frame, det)
    x, y, w, h = (int(round(v)) for v in cbox)
    tiles: list[np.ndarray] = []
    for name in available_effects():
        effect = get_effect(name, device=device)
        after = _render_effect(frame, det, effect, args.crop_size, device)
        left = frame[y:y + h, x:x + w].copy()
        right = after[y:y + h, x:x + w].copy()
        _label_half(left, "AVANT")
        _label_half(right, f"APRES - {name}")
        pair = np.hstack([left, right])
        cv2.imwrite(str(out / f"{name}.jpg"), pair, [cv2.IMWRITE_JPEG_QUALITY, 90])
        tile = right.copy()
        render.draw_text(tile, name, (16, 34), 0.9, (255, 255, 255), 2)
        tiles.append(tile)
        print(f"[OK] {name:14s} -> {out / (name + '.jpg')}")

    cv2.imwrite(str(out / "overview.jpg"), _sheet(tiles, cols=3),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"[OK] planche contact -> {out / 'overview.jpg'}")

    if args.video:
        cap = cv2.VideoCapture(args.video)
        pipe = Pipeline(Config(effect="learned", clean=True, device=device), source="video",
                        video_path=args.video)
        ok, vsrc = cap.read()
        for _ in range(5):
            ok, vsrc = cap.read()
        cap.release()
        if not ok:
            print("Vidéo illisible")
            return 1
        vsrc = pipe._resize_input(vsrc)
        raw = vsrc.copy()
        out_frame, info = pipe.process(vsrc, 0.0)
        if info["grid"] is not None:
            render.draw_grid(out_frame, info["grid"], info["box"])
            render.draw_landmarks(out_frame, info["anchors"], info["box"])
        at = pipe._split_at(info, vsrc.shape[1]) if info["box"] is not None else 0.5
        render.draw_split(out_frame, raw, at)
        render.draw_hud(out_frame, "learned", 0.0, pipe.device, pipe._hud_extra())
        cv2.imwrite(str(out / "live.jpg"), out_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"[OK] écran live -> {out / 'live.jpg'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
