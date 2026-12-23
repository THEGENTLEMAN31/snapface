"""Optimise le champ de déformation appris et l'écrit dans assets/learned_warp.pt.

    ./.venv/bin/python scripts/fit_warp.py                       # cible canonique
    ./.venv/bin/python scripts/fit_warp.py --image photo.jpg     # ancré sur un visage
    ./.venv/bin/python scripts/fit_warp.py --eye-mag 1.6 --preview out/fit.png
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

from snapface.config import LEARNED_WARP_PATH
from snapface.detector import FaceDetector
from snapface.effects.base import create_grid, sample
from snapface.fit import (DEFAULT_ANCHORS, Goal, anchors_from_image, fit, save,
                          to_grid, upsample)

TMP = Path("/tmp/opencode/sftest")
PHOTO = ("https://raw.githubusercontent.com/opencv/opencv/master/"
         "samples/data/lena.jpg")


def _preview_source(image: str | None) -> np.ndarray | None:
    if image:
        return cv2.imread(image)
    TMP.mkdir(parents=True, exist_ok=True)
    dst = TMP / "lena.jpg"
    if not dst.exists():
        try:
            urllib.request.urlretrieve(PHOTO, dst)
        except Exception:
            return None
    return cv2.imread(str(dst)) if dst.exists() else None


def _arrows(img: np.ndarray, field: torch.Tensor, anchors: dict, size: int = 256) -> None:
    """Petites flèches du déplacement du champ aux points de repère."""
    dense = np.ascontiguousarray(upsample(field, size, size)[0].detach().cpu().numpy())
    grid = to_grid(anchors)
    for name, (u, v) in grid.items():
        ix = min(max(int((u + 1) * 0.5 * (size - 1)), 0), size - 1)
        iy = min(max(int((v + 1) * 0.5 * (size - 1)), 0), size - 1)
        dx, dy = -dense[0, iy, ix] * 0.5 * size, -dense[1, iy, ix] * 0.5 * size
        p0 = (ix, iy)
        p1 = (int(ix + dx * 3), int(iy + dy * 3))
        cv2.arrowedLine(img, p0, p1, (0, 255, 255), 1, cv2.LINE_AA, tipLength=0.3)
        cv2.circle(img, p0, 3, (0, 255, 0), -1, cv2.LINE_AA)


def main() -> int:
    ap = argparse.ArgumentParser(description="Optimise le warp appris (Adam + grid_sample).")
    ap.add_argument("--image", default=None, help="Visage de référence (défaut : canonique)")
    ap.add_argument("--out", default=str(LEARNED_WARP_PATH))
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--control", type=int, default=9, help="Points de contrôle par côté")
    ap.add_argument("--eye-mag", type=float, default=1.45)
    ap.add_argument("--mouth-mag", type=float, default=1.28)
    ap.add_argument("--preview", default=None, help="PNG avant/après de contrôle")
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    anchors, source = DEFAULT_ANCHORS, "canonique"
    if args.image:
        anchors = anchors_from_image(args.image)
        source = str(args.image)
        print(f"Ancres détectées dans {args.image}: "
              + ", ".join(f"{k}=({u:.2f},{v:.2f})" for k, (u, v) in anchors.items()))

    goal = Goal(eye_mag=args.eye_mag, mouth_mag=args.mouth_mag,
                steps=args.steps, control=args.control)
    t0 = time.perf_counter()
    field, stats = fit(anchors, goal, device=device)
    elapsed = time.perf_counter() - t0

    path = save(Path(args.out), field, stats, source)
    print(f"[OK] champ {tuple(field.shape)} écrit dans {path} "
          f"({elapsed:.2f} s sur {device}, {goal.steps} itérations)")
    print(f"     agrandissement atteint: yeux x{stats['zones_mag'][0]:.2f}, "
          f"bouche x{stats['zones_mag'][1]:.2f} (cible x{goal.eye_mag:.2f} / "
          f"x{goal.mouth_mag:.2f})")
    print(f"     déplacement max: {stats['max_shift_px']:.1f} px sur un crop de 256")

    if args.preview:
        img = _preview_source(args.image)
        det = FaceDetector(0.6).detect(img) if img is not None else None
        if det is None:
            print("[WARN] pas de visage pour la prévisualisation")
        else:
            from snapface.geometry import crop_face

            crop, _ = crop_face(img, det.box)
            crop = cv2.resize(crop, (256, 256))
            tensor = torch.from_numpy(crop.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
            dense = upsample(field.cpu(), 256, 256)
            warped = sample(tensor, create_grid(256, 256, "cpu") + dense)
            after = warped.squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy() * 255.0
            after = np.ascontiguousarray(after.astype(np.uint8))
            _arrows(after, field, anchors)
            out = Path(args.preview)
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), np.hstack([crop, after]))
            print(f"[OK] aperçu avant/après: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
