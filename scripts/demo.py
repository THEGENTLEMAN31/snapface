"""Génère un showreel MP4 de tous les effets, sans webcam comme avec.

Usage :
    ./.venv/bin/python scripts/demo.py                     # -> out/showreel.mp4
    ./.venv/bin/python scripts/demo.py --image photo.jpg --per-effect 2.5
    ./.venv/bin/python scripts/demo.py --source webcam --out out/demo_cam.mp4
"""
import argparse
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch

from snapface.config import Config
from snapface.demo import KenBurns, make_showreel, timeline, total_duration
from snapface.effects import available_effects
from snapface.pipeline import open_capture

TMP = Path("/tmp/opencode/sftest")
DEFAULT_IMAGE = ("https://raw.githubusercontent.com/opencv/opencv/master/"
                 "samples/data/lena.jpg")


def load_photo(path: str | None) -> np.ndarray:
    """Photo d'entrée : chemin fourni, sinon téléchargement, sinon synthétique."""
    if path:
        img = cv2.imread(path)
        if img is not None:
            return img
        print(f"Impossible de lire {path}, repli sur la photo de test")
    TMP.mkdir(parents=True, exist_ok=True)
    dst = TMP / "lena.jpg"
    if not dst.exists():
        try:
            urllib.request.urlretrieve(DEFAULT_IMAGE, dst)
        except Exception:
            dst.unlink(missing_ok=True)
    if dst.exists():
        img = cv2.imread(str(dst))
        if img is not None:
            return img
    print("Téléchargement impossible : visage synthétique utilisé (YuNet peut échouer)")
    size = 720
    img = np.full((size, size, 3), 210, np.uint8)
    cv2.ellipse(img, (size // 2, size // 2), (size // 3, size // 2 + 20), 0, 0, 360,
                (200, 180, 160), -1)
    cv2.circle(img, (size // 2 - size // 8, size // 2 - size // 10), 16, (30, 30, 30), -1)
    cv2.circle(img, (size // 2 + size // 8, size // 2 - size // 10), 16, (30, 30, 30), -1)
    cv2.ellipse(img, (size // 2, size // 2 + size // 8), (size // 9, size // 7), 0, 0, 180,
                (30, 30, 30), 3)
    return img


def camera_frames(cfg: Config, size: tuple[int, int]):
    """Provider de frames webcam + capture (dernière frame valide en repli)."""
    cap, _ = open_capture(cfg, "webcam")
    if cap is None:
        raise ValueError(f"Caméra introuvable (indice {cfg.cam_index})")
    last: list[np.ndarray] = []

    def provider(index: int, t: float) -> np.ndarray:
        ok, frame = cap.read()
        if ok and frame is not None:
            last[:] = [cv2.resize(frame, size)]
        elif not last:
            last[:] = [np.zeros((size[1], size[0], 3), np.uint8)]
        return last[0].copy()

    return provider, cap


def video_frames(path: str, size: tuple[int, int]):
    """Provider de frames depuis un fichier vidéo, rebouclé pour tenir la durée."""
    cap, _ = open_capture(Config(), "video", path)
    if cap is None:
        raise ValueError(f"Vidéo illisible: {path}")

    def provider(index: int, t: float) -> np.ndarray:
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok:
            return np.zeros((size[1], size[0], 3), np.uint8)
        return cv2.resize(frame, size)

    return provider, cap


def main() -> int:
    ap = argparse.ArgumentParser(description="Showreel SnapFace (tous les effets).")
    ap.add_argument("--source", choices=["image", "webcam", "video"], default="image")
    ap.add_argument("--image", default=None, help="Photo d'entrée (mode image)")
    ap.add_argument("--video", default=None, help="Vidéo d'entrée (mode video)")
    ap.add_argument("--out", default="out/showreel.mp4", help="MP4 de sortie")
    ap.add_argument("--per-effect", type=float, default=3.0,
                    help="Durée par effet en secondes (défaut: 3.0)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA demandé mais indisponible, CPU utilisé.")
        device = "cpu"

    size = (args.width, args.height)
    cfg = Config(clean=True, device=device)
    cap = None
    if args.source == "webcam":
        cfg.input_w, cfg.input_h = size
        provider, cap = camera_frames(cfg, size)
    elif args.source == "video":
        if not args.video:
            print("--source video requiert --video PATH")
            return 1
        provider, cap = video_frames(args.video, size)
    else:
        ken = KenBurns(load_photo(args.image), size)
        duration = total_duration(timeline(available_effects(), args.per_effect))
        provider = lambda i, t: ken.frame(t / duration)  # noqa: E731

    out = Path(args.out)
    t0 = time.perf_counter()
    try:
        path = make_showreel(cfg, provider, out, size=size, fps=args.fps,
                             per_effect=args.per_effect)
    finally:
        if cap is not None:
            cap.release()
    elapsed = time.perf_counter() - t0
    print(f"[OK] showreel: {path} ({elapsed:.1f} s de rendu, device {device})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
