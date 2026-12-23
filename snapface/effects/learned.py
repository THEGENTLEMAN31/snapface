"""Effet appris : applique un champ de déformation optimisé (assets/learned_warp.pt)."""
from pathlib import Path

import torch

from ..config import LEARNED_WARP_PATH
from ..fit import load, upsample
from .base import Effect


class Learned(Effect):
    """Déformation issue de l'optimiseur, appliquée comme un simple décalage de grille."""

    name = "learned"

    def __init__(self, device: str = "cpu", **params):
        super().__init__(device=device, **params)
        self.field: torch.Tensor | None = None
        self.stats: dict = {}
        self.source: str = "absent"
        self._dense: dict[tuple[int, int], torch.Tensor] = {}
        path = self.params.get("field") or LEARNED_WARP_PATH
        if isinstance(path, torch.Tensor):
            self.field, self.source = path.to(device).float(), "tenseur"
        elif path is not None and Path(path).exists():
            data = load(Path(path))
            self.field = data["field"].to(device).float()
            self.stats = data.get("stats", {})
            self.source = data.get("source", str(path))

    @property
    def ready(self) -> bool:
        return self.field is not None

    @property
    def zones(self) -> list:
        """([[x, y, facteur, sigma]] en coordonnées grille) pour les overlays."""
        return self.stats.get("zones", [])

    def warp(self, grid: torch.Tensor, anchors: dict | None = None) -> torch.Tensor:
        if self.field is None:
            return grid
        h, w = grid.shape[-2:]
        dense = self._dense.get((h, w))
        if dense is None:
            dense = upsample(self.field, h, w).to(grid.device)
            self._dense[(h, w)] = dense
        return grid + dense
