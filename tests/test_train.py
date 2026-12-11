"""Pruebas de partición, probabilidades y aumento en train.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

cv2 = pytest.importorskip("cv2")
features = pytest.importorskip("features")
train = pytest.importorskip("train")


@pytest.fixture()
def cfg() -> dict:
    """Carga la configuración real del repositorio."""
    return features.load_config(ROOT / "config.yaml")


def _write_image(path: Path, value: int = 120) -> None:
    """Crea una imagen BGR sintética del tamaño de parche configurado."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((96, 96, 3), value, dtype=np.uint8)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"No se pudo escribir {path}")


def _record(path: Path, root: Path, label: int) -> train.ImageRecord:
    """Construye un registro con su clave relativa a crops."""
    return train.ImageRecord(
        path=path,
        key=path.relative_to(root).as_posix(),
        class_name=path.parent.name,
        label=label,
    )


def test_split_has_no_leakage(tmp_path: Path, cfg: dict) -> None:
    """Ningún recorte aparece en más de una partición."""
    records = [
        train.ImageRecord(
            path=tmp_path / "crops" / class_name / f"{class_name}_{index}.jpg",
            key=f"{class_name}/{class_name}_{index}.jpg",
            class_name=class_name,
            label=label,
        )
        for label, class_name in enumerate(cfg["classes"])
        for index in range(12)
    ]
    splits_path = tmp_path / "splits.json"

    splits = train.load_or_create_splits(records, splits_path, cfg)

    assert set(splits) == {record.key for record in records}
    assert set(splits.values()) <= set(train.SPLIT_NAMES)
    by_split = {
        name: {key for key, split in splits.items() if split == name}
        for name in train.SPLIT_NAMES
    }
    assert not (by_split["train"] & by_split["val"])
    assert not (by_split["train"] & by_split["test"])
    assert not (by_split["val"] & by_split["test"])

    for class_name in cfg["classes"]:
        for split_name in train.SPLIT_NAMES:
            assert any(
                key.startswith(f"{class_name}/")
                for key in by_split[split_name]
            ), f"{class_name} quedó sin imágenes en {split_name}"

    payload = json.loads(splits_path.read_text("utf-8"))
    assert payload["scope"] == "image"
    assert payload["splits"] == splits
    assert train.load_or_create_splits(records, splits_path, cfg) == splits


def test_ann_probabilities_sum_to_one() -> None:
    """La salida softmax de la ANN suma 1 por muestra."""
    pytest.importorskip("torch")
    model = train.build_ann_model(
        input_dim=features.HIST_SIZE,
        hidden_sizes=[32, 16],
        dropout=0.1,
    )
    rng = np.random.default_rng(0)
    X = rng.normal(size=(7, features.HIST_SIZE)).astype(np.float32)

    probabilities = train.predict_proba_ann(model, X, device="cpu")

    assert probabilities.shape == (7, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    assert np.all(probabilities >= 0.0)


def test_collect_records_ignores_extra_classes(
    tmp_path: Path,
    cfg: dict,
) -> None:
    """train.py solo usa hpc/bigdata, aunque la config declare `ninguno`."""
    cfg = {
        **cfg,
        "paths": dict(cfg["paths"]),
        "classes": ["hpc", "bigdata", "ninguno"],
    }
    crops = tmp_path / "crops"
    cfg["paths"]["crops_dir"] = str(crops)
    for class_name in ("hpc", "bigdata", "ninguno"):
        _write_image(crops / class_name / "img_000.jpg")

    records = train.collect_image_records(cfg)

    assert train.TRAIN_CLASSES == ("hpc", "bigdata")
    assert {record.class_name for record in records} == {"hpc", "bigdata"}
    assert {record.label for record in records} == {0, 1}
    assert not any("ninguno" in record.key for record in records)


def test_augment_only_applies_to_train(
    tmp_path: Path,
    cfg: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """build_feature_matrix no aumenta validación; sí aumenta train."""
    cfg = {
        **cfg,
        "paths": dict(cfg["paths"]),
        "augment": dict(cfg["augment"]),
    }
    cfg["paths"]["crops_dir"] = str(tmp_path / "crops")
    cfg["augment"]["copies_per_crop"] = 2

    root = tmp_path / "crops"
    train_path = root / "hpc" / "p1_000.jpg"
    val_path = root / "hpc" / "p2_000.jpg"
    _write_image(train_path)
    _write_image(val_path, value=90)

    records = [
        _record(train_path, root, 0),
        _record(val_path, root, 0),
    ]
    splits = {records[0].key: "train", records[1].key: "val"}
    calls: list[int] = []

    def fake_augment(
        image: np.ndarray,
        rng: np.random.Generator,
        config: dict,
    ) -> np.ndarray:
        calls.append(1)
        return image.copy()

    monkeypatch.setattr(features, "augment", fake_augment)

    X_val, y_val, _ = train.build_feature_matrix(
        cfg,
        records,
        splits,
        "val",
        augment_data=False,
    )
    assert calls == []
    expected = features.extract(
        features.resize_patch(
            features.load_image(val_path),
            int(cfg["patch"]["out_size"]),
        )
    )
    assert X_val.shape == (1, features.HIST_SIZE)
    assert np.allclose(X_val[0], expected)
    assert y_val.tolist() == [0]

    X_train, y_train, _ = train.build_feature_matrix(
        cfg,
        records,
        splits,
        "train",
        augment_data=True,
    )
    assert len(calls) == 2
    assert X_train.shape == (3, features.HIST_SIZE)
    assert y_train.tolist() == [0, 0, 0]


def test_prepared_data_never_loads_test(
    tmp_path: Path,
    cfg: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """train.py prepara train y val, pero nunca abre imágenes de test."""
    cfg = {
        **cfg,
        "paths": dict(cfg["paths"]),
        "augment": dict(cfg["augment"]),
    }
    crops = tmp_path / "crops"
    cfg["paths"]["crops_dir"] = str(crops)
    cfg["paths"]["models_dir"] = str(tmp_path / "models")
    cfg["augment"]["copies_per_crop"] = 2

    for label, class_name in enumerate(cfg["classes"]):
        for index in range(5):
            _write_image(
                crops / class_name / f"{class_name}_{index}.jpg",
                value=60 + index * 20,
            )

    original_load = features.load_image
    loaded: list[Path] = []

    def tracking_load(path: str | Path) -> np.ndarray:
        loaded.append(Path(path))
        return original_load(path)

    def fake_augment(
        image: np.ndarray,
        rng: np.random.Generator,
        config: dict,
    ) -> np.ndarray:
        return image.copy()

    monkeypatch.setattr(features, "load_image", tracking_load)
    monkeypatch.setattr(features, "augment", fake_augment)

    data = train.build_prepared_data(cfg)
    test_keys = {
        key for key, split in data.splits.items()
        if split == "test"
    }
    assert test_keys
    assert not any(
        path.relative_to(crops).as_posix() in test_keys for path in loaded
    )
    train_keys = sum(
        1 for split in data.splits.values() if split == "train"
    )
    assert data.X_train.shape[0] == (
        train_keys * (1 + int(cfg["augment"]["copies_per_crop"]))
    )
