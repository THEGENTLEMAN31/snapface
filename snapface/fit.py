"""Champ de déformation *optimisé* : la cible est un facteur d'agrandissement local.

Un filtre classique écrit la formule du warp à la main (un blob radial centré sur
les yeux). Ici la déformation est un champ de contrôle 2D dont on ne fixe que
*ce qu'on veut obtenir* — combien de fois les yeux et la bouche doivent être
agrandis — puis Adam cherche le champ qui respecte cette cible sous contraintes
de lissure et d'inversibilité (pas de pli).

Le champ est exprimé dans le repère normalisé du visage, donc il se transfère à
n'importe quel visage et s'applique en live pour le prix d'une addition de
tenseurs.
"""
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .geometry import anchors_in_crop, crop_face, landmarks_to_norm

DEFAULT_ANCHORS = {
    "eye_r": (0.39, 0.44),
    "eye_l": (0.61, 0.44),
    "nose": (0.50, 0.58),
    "mouth_r": (0.43, 0.71),
    "mouth_l": (0.57, 0.71),
}


@dataclass
class Goal:
    """Cible de l'optimisation, exprimée en facteurs d'agrandissement locaux."""

    eye_mag: float = 1.45
    eye_sigma: float = 0.24
    mouth_mag: float = 1.28
    mouth_sigma: float = 0.20
    control: int = 9
    steps: int = 500
    lr: float = 0.06
    smoothing: float = 3e-4
    outside: float = 1e-2
    resolution: int = 128


def to_grid(anchors: dict) -> dict:
    """Ancres normalisées [0,1] -> coordonnées grille [-1,1]."""
    return {k: (2.0 * float(u) - 1.0, 2.0 * float(v) - 1.0) for k, (u, v) in anchors.items()}


def zones(anchors: dict, goal: Goal) -> list[tuple[tuple[float, float], float, float]]:
    """Zones d'agrandissement : centre (grille), facteur cible, rayon d'influence."""
    a = to_grid(anchors)
    eye = ((a["eye_l"][0] + a["eye_r"][0]) / 2.0, (a["eye_l"][1] + a["eye_r"][1]) / 2.0)
    mouth = ((a["mouth_l"][0] + a["mouth_r"][0]) / 2.0,
             (a["mouth_l"][1] + a["mouth_r"][1]) / 2.0)
    return [(eye, goal.eye_mag, goal.eye_sigma), (mouth, goal.mouth_mag, goal.mouth_sigma)]


def upsample(field: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Champ grossier (1,2,K,K) -> champ dense (1,2,h,w), interpolation bicubique."""
    return F.interpolate(field, size=(h, w), mode="bicubic", align_corners=True)


def magnification(field: torch.Tensor, size: int) -> torch.Tensor:
    """Carte (1,1,S,S) du facteur d'agrandissement local (1/det J du warp)."""
    d = upsample(field, size, size)
    step = 2.0 / (size - 1)
    du = (d[:, :, :, 1:] - d[:, :, :, :-1]) / step
    dv = (d[:, :, 1:, :] - d[:, :, :-1, :]) / step
    a, b = du[:, :, :-1, :], dv[:, :, :, :-1]
    det = (1.0 + a[:, 0:1]) * (1.0 + b[:, 1:2]) - a[:, 1:2] * b[:, 0:1]
    return 1.0 / det.clamp(0.25, 4.0)


def _weights(size: int, zs, device: str):
    ys, xs = torch.meshgrid(torch.linspace(-1.0, 1.0, size, device=device),
                            torch.linspace(-1.0, 1.0, size, device=device), indexing="ij")
    wmap = torch.zeros_like(xs)
    tmap = torch.ones_like(xs)
    for (cu, cv), mag, sigma in zs:
        wk = torch.exp(-((xs - cu) ** 2 + (ys - cv) ** 2) / (2.0 * sigma * sigma))
        wmap = torch.maximum(wmap, wk)
        tmap = tmap + wk * (mag - 1.0)
    return wmap[None, None], tmap.clamp(1.0, 2.5)[None, None]


def fit(anchors: dict | None = None, goal: Goal | None = None, device: str = "cpu",
        seed: int = 0) -> tuple[torch.Tensor, dict]:
    """Optimise le champ de contrôle ; retourne (champ (1,2,K,K), mesures)."""
    goal = goal or Goal()
    anchors = anchors or DEFAULT_ANCHORS
    size = goal.resolution
    torch.manual_seed(seed)
    wmap, tmap = _weights(size, zones(anchors, goal), device)
    band = wmap[:, :, :-1, :-1]
    target = tmap[:, :, :-1, :-1]
    ctrl = torch.zeros(1, 2, goal.control, goal.control, device=device, requires_grad=True)
    opt = torch.optim.Adam([ctrl], lr=goal.lr)
    loss_mag = torch.zeros(())
    for _ in range(goal.steps):
        opt.zero_grad()
        dense = upsample(ctrl, size, size)
        step = 2.0 / (size - 1)
        du = (dense[:, :, :, 1:] - dense[:, :, :, :-1]) / step
        dv = (dense[:, :, 1:, :] - dense[:, :, :-1, :]) / step
        a, b = du[:, :, :-1, :], dv[:, :, :, :-1]
        det = (1.0 + a[:, 0:1]) * (1.0 + b[:, 1:2]) - a[:, 1:2] * b[:, 0:1]
        mag = 1.0 / det.clamp(0.25, 4.0)
        loss_mag = (band * (mag - target) ** 2).mean()
        tv = (ctrl[..., 1:, :] - ctrl[..., :-1, :]).abs().mean() \
            + (ctrl[..., :, 1:] - ctrl[..., :, :-1]).abs().mean()
        far = ((1.0 - wmap) * dense ** 2).mean()
        fold = torch.relu(0.4 - det).pow(2).mean()
        loss = loss_mag + goal.smoothing * tv * goal.control + goal.outside * far + 10.0 * fold
        loss.backward()
        opt.step()
        with torch.no_grad():
            # bord du champ figé à zéro : la déformation ne tire jamais le fond.
            ctrl[:, :, 0, :] = 0.0
            ctrl[:, :, -1, :] = 0.0
            ctrl[:, :, :, 0] = 0.0
            ctrl[:, :, :, -1] = 0.0
    field = ctrl.detach()
    stats = measure(field, zones(anchors, goal), size)
    stats["loss"] = float(loss_mag.detach())
    stats["goal"] = asdict(goal)
    stats["zones"] = [[float(c[0]), float(c[1]), float(m), float(s)]
                      for c, m, s in zones(anchors, goal)]
    return field, stats


def measure(field: torch.Tensor, zs, size: int = 128) -> dict:
    """Mesures sur un champ : agrandissement atteint par zone, déplacement max."""
    mag = magnification(field, size)[0, 0]
    values = []
    for (cu, cv), _mag, sigma in zs:
        ix = int(round((cu + 1.0) * 0.5 * (size - 1)))
        iy = int(round((cv + 1.0) * 0.5 * (size - 1)))
        values.append(float(mag[max(iy, 0), max(ix, 0)]))
    return {"zones_mag": values,
            "max_shift_px": float(field.abs().max()) * 256.0 / 2.0}


def save(path: Path, field: torch.Tensor, stats: dict, source: str = "canonique") -> Path:
    """Écrit le champ et son contexte (cible, zones, mesures) dans un .pt."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"field": field.detach().cpu(), "stats": stats, "source": source}, path)
    return path


def load(path: Path) -> dict:
    """Charge un champ ; accepte aussi un tenseur nu."""
    data = torch.load(Path(path), map_location="cpu", weights_only=False)
    if isinstance(data, torch.Tensor):
        return {"field": data, "stats": {}, "source": "?"}
    if "field" not in data:
        raise ValueError(f"Champ appris illisible: {path}")
    return data


def anchors_from_image(image_path: str, detector=None) -> dict:
    """Ancres normalisées dans le crop carré d'une photo (pour un fit sur mesure)."""
    import cv2

    from .detector import FaceDetector

    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Impossible de lire l'image: {image_path}")
    det = (detector or FaceDetector()).detect(img)
    if det is None:
        raise ValueError(f"Aucun visage détecté dans {image_path}")
    crop, cbox = crop_face(img, det.box)
    return anchors_in_crop(landmarks_to_norm(det.landmarks, det.box), det.box, cbox)
