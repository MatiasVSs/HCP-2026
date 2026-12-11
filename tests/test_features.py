"""Pruebas unitarias de las funciones y etapas de features.py."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
features = importlib.import_module("features")

CONFIG_PATH = ROOT / "config.yaml"
SPLIT_NAMES = ("train", "val", "test")


@pytest.fixture()
def cfg() -> dict[str, Any]:
    """Carga la configuración real del repositorio."""
    return features.load_config(CONFIG_PATH)


def _temp_config(tmp_path: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Devuelve una copia de la configuración con rutas temporales."""
    temp_cfg = dict(cfg)
    temp_cfg["paths"] = {
        "input_dir": str(tmp_path / "data"),
        "output_dir": str(tmp_path / "dataset"),
    }
    temp_cfg["augment"] = dict(cfg["augment"])
    return temp_cfg


def _write_dummy_image(path: Path, value: int = 120) -> None:
    """Crea una imagen sintética de color uniforme."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((16, 16, 3), value, dtype=np.uint8)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"No se pudo crear la imagen de prueba: {path}")


def _snapshot(directory: Path) -> dict[str, bytes]:
    """Fotografía el contenido de una carpeta para detectar cambios."""
    if not directory.is_dir():
        return {}
    return {
        path.name: path.read_bytes()
        for path in sorted(directory.iterdir())
        if path.is_file()
    }


def test_resize_patch_returns_square_images(cfg: dict[str, Any]) -> None:
    """Todos los parches normalizados miden out_size x out_size."""
    out_size = int(cfg["patch"]["out_size"])
    sizes = [(10, 15), (200, 180), (out_size, out_size)]
    for height, width in sizes:
        crop = np.zeros((height, width, 3), dtype=np.uint8)
        resized = features.resize_patch(crop, out_size)
        assert resized.shape[:2] == (out_size, out_size)


def test_extract_returns_144_values(cfg: dict[str, Any]) -> None:
    """El descriptor HSV tiene 144 valores y está normalizado."""
    rng = np.random.default_rng(0)
    crop = rng.integers(0, 256, size=(24, 24, 3), dtype=np.uint8)
    descriptor = features.extract(crop)
    assert descriptor.shape == (features.HIST_SIZE,)
    assert descriptor.size == 144
    assert np.isclose(float(descriptor.sum()), 1.0)


def test_augment_preserves_shape_dtype_and_is_reproducible(
    cfg: dict[str, Any],
) -> None:
    """El aumento mantiene forma y dtype y es determinista."""
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, size=(40, 36, 3), dtype=np.uint8)
    first = features.augment(image, np.random.default_rng(123), cfg)
    second = features.augment(image, np.random.default_rng(123), cfg)
    assert first.shape == image.shape
    assert first.dtype == image.dtype
    assert np.array_equal(first, second)


def test_augment_stage_only_writes_train_aug(
    tmp_path: Path,
    cfg: dict[str, Any],
) -> None:
    """La etapa augment escribe en train_aug y no toca val ni test."""
    temp_cfg = _temp_config(tmp_path, cfg)
    temp_cfg["augment"]["copies_per_crop"] = 2
    splits_dir = Path(temp_cfg["paths"]["output_dir"]) / "splits"
    _write_dummy_image(splits_dir / "train" / "hpc" / "foto_a_0.jpg")
    _write_dummy_image(splits_dir / "val" / "hpc" / "foto_b_0.jpg", 90)
    _write_dummy_image(splits_dir / "test" / "hpc" / "foto_c_0.jpg", 60)

    val_before = _snapshot(splits_dir / "val")
    test_before = _snapshot(splits_dir / "test")

    features.run_augment(temp_cfg, overwrite=False)

    augmented = sorted(
        path.name
        for path in (splits_dir / "train_aug" / "hpc").iterdir()
        if path.is_file()
    )
    assert augmented == ["foto_a_0_aug1.jpg", "foto_a_0_aug2.jpg"]
    assert _snapshot(splits_dir / "val") == val_before
    assert _snapshot(splits_dir / "test") == test_before
    assert not (splits_dir / "val" / "train_aug").exists()
    assert not (splits_dir / "test" / "train_aug").exists()


def test_split_assigns_each_photo_to_one_partition(
    tmp_path: Path,
    cfg: dict[str, Any],
) -> None:
    """Una foto de origen nunca aparece en dos particiones."""
    temp_cfg = _temp_config(tmp_path, cfg)
    crops_dir = Path(temp_cfg["paths"]["output_dir"]) / "crops" / "hpc"
    photos = ["foto_a", "foto_b", "foto_c", "foto_con_guiones"]
    for photo in photos:
        _write_dummy_image(crops_dir / f"{photo}_0.jpg")

    features.run_split(temp_cfg, overwrite=False)

    splits_dir = Path(temp_cfg["paths"]["output_dir"]) / "splits"
    payload = json.loads((splits_dir / "splits.json").read_text("utf-8"))
    assignment = payload["splits"]

    assert payload["seed"] == int(temp_cfg["seed"])
    assert set(assignment) == set(photos)
    assert set(assignment.values()) == set(SPLIT_NAMES)

    for photo, expected_split in assignment.items():
        found = []
        for split_name in SPLIT_NAMES:
            class_dir = splits_dir / split_name / "hpc"
            if class_dir.is_dir() and list(class_dir.glob(f"{photo}_*.jpg")):
                found.append(split_name)
        assert found == [expected_split]


def _solid_patch(
    cfg: dict[str, Any],
    class_name: str,
    size: int = 32,
) -> np.ndarray:
    """Crea un parche BGR uniforme dentro del rango HSV de una clase."""
    limits = cfg["color"]["ranges"][class_name]
    low, high = limits["lo"], limits["hi"]
    hue = (int(low[0]) + int(high[0])) // 2
    saturation = (int(low[1]) + int(high[1])) // 2
    value = (int(low[2]) + int(high[2])) // 2
    pixel = np.uint8([[[hue, saturation, value]]])
    bgr = cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0]
    return np.tile(bgr, (size, size, 1)).astype(np.uint8)


def test_hsv_label_classifies_lilac_teal_and_gray(
    cfg: dict[str, Any],
) -> None:
    """Los colores sintéticos caen en la etiqueta esperada."""
    lilac = _solid_patch(cfg, features.LABEL_HPC)
    teal = _solid_patch(cfg, features.LABEL_BIGDATA)
    gray = np.full((32, 32, 3), 128, dtype=np.uint8)

    assert features.hsv_label(lilac, cfg) == features.LABEL_HPC
    assert features.hsv_label(teal, cfg) == features.LABEL_BIGDATA
    assert features.hsv_label(gray, cfg) == features.REVIEW_LABEL
