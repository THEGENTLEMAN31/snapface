"""Tests du warp appris : convergence de l'optimiseur, symétrie, chargement."""
from pathlib import Path

import numpy as np
import pytest
import torch

from snapface.config import LEARNED_WARP_PATH
from snapface.effects import available_effects, get_effect
from snapface.fit import (DEFAULT_ANCHORS, Goal, fit, load, magnification, save,
                          upsample, zones)

SIZE = 64


def _short_fit(**kw) -> tuple[torch.Tensor, dict]:
    goal = Goal(steps=160, resolution=64, **kw)
    return fit(DEFAULT_ANCHORS, goal, device="cpu")


def test_optimizer_reaches_the_magnification_target():
    field, stats = _short_fit()
    eye_mag = stats["zones_mag"][0]
    assert eye_mag > 1.2, f"les yeux ne sont pas agrandis ({eye_mag:.2f})"
    assert stats["max_shift_px"] > 1.0, "le champ doit bouger les pixels"
    assert abs(stats["zones_mag"][1] - 1.0) > 0.05, "la bouche doit aussi changer"


def test_field_border_is_pinned_to_zero():
    """La déformation ne doit jamais tirer le fond : bord du champ exactement nul."""
    field, _ = _short_fit()
    for edge in (field[:, :, 0, :], field[:, :, -1, :], field[:, :, :, 0], field[:, :, :, -1]):
        assert torch.count_nonzero(edge) == 0
    assert float(field.abs().max()) > 0.01, "le centre du champ doit bouger"


def test_field_stays_smooth_and_fold_free():
    field, _ = _short_fit()
    assert torch.isfinite(field).all()
    assert float(field.abs().max()) < 0.25, "déplacement hors de contrôle"
    mag = magnification(field, 64)
    assert float(mag.min()) > 0.5 and float(mag.max()) < 2.5


def test_upsample_and_zones_shapes():
    field, stats = _short_fit()
    assert upsample(field, 96, 96).shape == (1, 2, 96, 96)
    assert magnification(field, 64).shape == (1, 1, 63, 63)
    zs = zones(DEFAULT_ANCHORS, Goal())
    assert len(zs) == 2 and all(len(z) == 3 for z in zs)
    assert stats["zones"][0][2] == pytest.approx(Goal().eye_mag)


def test_save_and_load_roundtrip(tmp_path: Path):
    field, stats = _short_fit()
    path = save(tmp_path / "warp.pt", field, stats, "test")
    data = load(path)
    assert torch.equal(data["field"], field)
    assert data["source"] == "test"
    assert data["stats"]["zones_mag"]


def test_learned_effect_is_registered_and_loads_the_asset():
    assert "learned" in available_effects()
    if not LEARNED_WARP_PATH.exists():
        pytest.skip("assets/learned_warp.pt absent")
    effect = get_effect("learned", device="cpu")
    assert effect.ready
    crop = torch.rand(1, 3, SIZE, SIZE)
    out = effect.apply(crop)
    assert out.shape == crop.shape
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    assert (out - crop).abs().max().item() > 1e-3, "le chunk appris doit déformer"


def test_learned_effect_without_field_is_identity():
    effect = get_effect("learned", device="cpu", params={"field": "/nope/warp.pt"})
    assert not effect.ready
    crop = torch.rand(1, 3, SIZE, SIZE)
    assert torch.allclose(effect.apply(crop), crop, atol=1e-5)


def test_learned_field_transfers_to_another_face_size():
    """Le champ est normalisé : il s'applique à n'importe quelle taille de crop."""
    effect = get_effect("learned", device="cpu")
    if not effect.ready:
        pytest.skip("assets/learned_warp.pt absent")
    for size in (48, 128):
        out = effect.apply(torch.rand(1, 3, size, size))
        assert out.shape == (1, 3, size, size)
        assert np.isfinite(out.numpy()).all()
