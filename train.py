"""Entrena la ANN y la SVM para clasificar HPC vs Big Data.

Uso:
    python train.py --config config.yaml --model ann --mode sweep --count 30
    python train.py --config config.yaml --model svm --mode sweep
    python train.py --config config.yaml --model all --mode final
    python train.py --config config.yaml --model ann --mode single
"""

from __future__ import annotations

import argparse
import csv
import functools
import itertools
import json
import math
import random
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import yaml

import features

SPLIT_NAMES = ("train", "val", "test")
TRAIN_CLASSES = ("hpc", "bigdata")
MODEL_CHOICES = ("ann", "svm", "all")
WANDB_MODES = ("online", "offline", "disabled")
CSV_FIELDS = (
    "sweep_id",
    "model",
    "run_name",
    "timestamp",
    "val_accuracy",
    "val_macro_f1",
    "train_seconds",
    "inference_ms_per_sample",
    "params_json",
    "per_class_json",
    "confusion_matrix_json",
)
_SELECTED_DEVICE: str | None = None


@dataclass(frozen=True)
class ImageRecord:
    """Un recorte etiquetado y su clave relativa dentro de crops."""

    path: Path
    key: str
    class_name: str
    label: int


@dataclass
class PreparedData:
    """Matrices normalizadas listas para entrenar; test nunca se carga."""

    cfg: dict[str, Any]
    splits: dict[str, str]
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    normalizer: dict[str, Any]
    class_names: list[str]
    split_counts: dict[str, dict[str, int]]


@dataclass
class TrialResult:
    """Resultado de una corrida de entrenamiento."""

    params: dict[str, Any]
    metrics: dict[str, Any]
    train_seconds: float
    inference_ms_per_sample: float
    history: list[dict[str, float]]
    model: Any = None


def models_dir(cfg: dict[str, Any]) -> Path:
    """Devuelve la carpeta de artefactos del modelo."""
    value = cfg.get("paths", {}).get("models_dir")
    if value:
        return Path(value)
    return Path(cfg["paths"]["output_dir"]).parent / "models"


def crops_dir(cfg: dict[str, Any]) -> Path:
    """Devuelve la carpeta de recortes etiquetados."""
    value = cfg.get("paths", {}).get("crops_dir")
    if value:
        return Path(value)
    return Path(cfg["paths"]["output_dir"]) / "crops"


def set_seeds(seed: int) -> None:
    """Fija semillas de Python, NumPy y PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_device(cfg: dict[str, Any]) -> str:
    """Devuelve 'cuda' si está disponible; si no, 'cpu'."""
    global _SELECTED_DEVICE
    if _SELECTED_DEVICE is not None:
        return _SELECTED_DEVICE
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("Falta 'torch'. Instala requirements.txt.") from exc

    requested = str(cfg.get("ann", {}).get("device", "auto")).lower()
    has_cuda = bool(torch.cuda.is_available())
    if requested == "cuda" and not has_cuda:
        print("Aviso: se pidió CUDA pero no está disponible; se usará CPU.")
        _SELECTED_DEVICE = "cpu"
    elif requested in ("auto", "cuda") and has_cuda:
        print(f"Dispositivo ANN: cuda ({torch.cuda.get_device_name(0)})")
        _SELECTED_DEVICE = "cuda"
    else:
        print("Dispositivo ANN: cpu")
        _SELECTED_DEVICE = "cpu"
    return _SELECTED_DEVICE


def to_python(value: Any) -> Any:
    """Convierte escalares de NumPy a tipos serializables."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): to_python(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_python(item) for item in value]
    return value


def merge_defaults(
    defaults: dict[str, Any],
    overrides: dict[str, Any] | None,
) -> dict[str, Any]:
    """Completa una configuración con los valores por defecto."""
    merged = dict(defaults)
    for key, value in (overrides or {}).items():
        if key in merged:
            merged[key] = value
    return to_python(merged)


def class_index_map(cfg: dict[str, Any]) -> dict[str, int]:
    """Mapea cada clase de entrenamiento a su índice.

    Solo se usan `TRAIN_CLASSES` (`hpc`=0, `bigdata`=1); cualquier otra
    clase declarada en la configuración (p. ej. `ninguno`) se ignora.
    """
    return {name: index for index, name in enumerate(TRAIN_CLASSES)}


def collect_image_records(cfg: dict[str, Any]) -> list[ImageRecord]:
    """Recolecta los recortes de las carpetas de clase de entrenamiento."""
    configured = [str(name) for name in cfg.get("classes", [])]
    extra = [name for name in configured if name not in TRAIN_CLASSES]
    if extra:
        print(
            f"Aviso: train.py solo usa {list(TRAIN_CLASSES)}; "
            f"se ignoran {extra} de la configuración."
        )
    mapping = class_index_map(cfg)
    root = crops_dir(cfg)
    records: list[ImageRecord] = []
    for class_name in TRAIN_CLASSES:
        directory = root / class_name
        if not directory.is_dir():
            print(f"Aviso: no existe la carpeta de clase {directory}")
            continue
        for path in features.list_images(directory):
            records.append(
                ImageRecord(
                    path=path,
                    key=path.relative_to(root).as_posix(),
                    class_name=class_name,
                    label=mapping[class_name],
                )
            )
    if not records:
        raise SystemExit(f"No se encontraron recortes en {root}")
    return records


def load_or_create_splits(
    records: Sequence[ImageRecord],
    splits_path: str | Path,
    cfg: dict[str, Any],
) -> dict[str, str]:
    """Carga o crea `recorte -> conjunto`, estratificado por clase."""
    keys = sorted({record.key for record in records})
    if not keys:
        raise ValueError("No hay recortes para particionar")

    path = Path(splits_path)
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError(f"Partición inválida en {path}")
        mapping = payload.get("splits")
        is_image_split = (
            payload.get("scope") == "image"
            and payload.get("version") == 2
        )
        if is_image_split and isinstance(mapping, dict):
            invalid = {
                value for value in mapping.values()
                if value not in SPLIT_NAMES
            }
            if invalid:
                raise ValueError(
                    f"Particiones desconocidas en {path}: {invalid}"
                )
            missing = sorted(set(keys) - set(mapping))
            if missing:
                raise ValueError(
                    "La partición existente no contiene estos recortes: "
                    f"{missing}. Borra {path} si cambió el dataset."
                )
            return {key: str(mapping[key]) for key in keys}
        print(
            f"Aviso: {path} usa un formato antiguo; "
            "se regenerará por recorte."
        )

    ratios = {name: float(value) for name, value in cfg["split"].items()}
    by_class: dict[str, list[str]] = {}
    for record in records:
        by_class.setdefault(record.class_name, []).append(record.key)

    mapping: dict[str, str] = {}
    for index, class_name in enumerate(sorted(by_class)):
        mapping.update(
            features.split_items(
                by_class[class_name],
                ratios,
                int(cfg["seed"]) + index,
            )
        )
    payload = {
        "version": 2,
        "scope": "image",
        "seed": int(cfg["seed"]),
        "ratios": ratios,
        "splits": mapping,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    return mapping


def split_counts(
    records: Sequence[ImageRecord],
    splits: dict[str, str],
    class_names: Sequence[str],
) -> dict[str, dict[str, int]]:
    """Cuenta imágenes por conjunto y por clase."""
    table = {
        split: {name: 0 for name in class_names}
        for split in SPLIT_NAMES
    }
    for record in records:
        split = splits.get(record.key)
        if split in table:
            table[split][record.class_name] += 1
    return table


def log_split_summary(
    class_names: Sequence[str],
    table: dict[str, dict[str, int]],
) -> None:
    """Imprime imágenes por conjunto y por clase."""
    print("Partición por recorte:")
    for split in SPLIT_NAMES:
        total = sum(table[split].values())
        detail = ", ".join(
            f"{name}={table[split][name]}" for name in class_names
        )
        print(f"  {split}: imágenes={total} ({detail})")
    for split in ("val", "test"):
        for name in class_names:
            if table[split][name] == 0:
                print(f"Aviso: la clase '{name}' quedó vacía en {split}.")


def records_for_split(
    records: Sequence[ImageRecord],
    splits: dict[str, str],
    split_name: str,
) -> list[ImageRecord]:
    """Filtra los recortes de un conjunto."""
    return [
        record for record in records
        if splits.get(record.key) == split_name
    ]


def build_feature_matrix(
    cfg: dict[str, Any],
    records: Sequence[ImageRecord],
    splits: dict[str, str],
    split_name: str,
    *,
    augment_data: bool,
    normalizer: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[ImageRecord]]:
    """Construye la matriz HSV de un conjunto.

    Solo aplica `features.augment` cuando `augment_data` es True. Para val y
    test siempre se usa el recorte original.
    """
    selected = records_for_split(records, splits, split_name)
    descriptors: list[np.ndarray] = []
    labels: list[int] = []
    out_size = int(cfg["patch"]["out_size"])
    copies = int(cfg["augment"]["copies_per_crop"]) if augment_data else 0
    copies = max(copies, 0)

    for record in selected:
        image = features.resize_patch(features.load_image(record.path), out_size)
        descriptors.append(features.extract(image))
        labels.append(record.label)
        if not augment_data:
            continue
        seed_name = f"{record.class_name}/{record.path.name}"
        for copy_index in range(1, copies + 1):
            rng = features.rng_for_crop(seed_name, copy_index, int(cfg["seed"]))
            augmented = features.augment(image, rng, cfg)
            descriptors.append(features.extract(augmented))
            labels.append(record.label)

    if descriptors:
        matrix = np.asarray(descriptors, dtype=np.float32)
    else:
        matrix = np.empty((0, features.HIST_SIZE), dtype=np.float32)
    target = np.asarray(labels, dtype=np.int64)
    if normalizer is not None:
        matrix = features.apply_standardizer(matrix, normalizer)
    return matrix, target, selected


def validate_training_classes(
    y_train: np.ndarray,
    class_names: Sequence[str],
) -> None:
    """Exige que train contenga `hpc` y `bigdata`."""
    expected = set(range(len(class_names)))
    present = set(int(value) for value in np.unique(y_train))
    missing = sorted(expected - present)
    if missing:
        names = [class_names[index] for index in missing]
        raise SystemExit(
            "Faltan clases en train: "
            f"{names}. Revisa la partición o agrega recortes."
        )


def build_prepared_data(cfg: dict[str, Any]) -> PreparedData:
    """Carga recortes, crea/reutiliza la partición y normaliza con train."""
    class_names = list(TRAIN_CLASSES)
    records = collect_image_records(cfg)
    splits_path = models_dir(cfg) / "splits.json"
    splits = load_or_create_splits(records, splits_path, cfg)

    table = split_counts(records, splits, class_names)
    log_split_summary(class_names, table)

    raw_train, y_train_raw, _ = build_feature_matrix(
        cfg,
        records,
        splits,
        "train",
        augment_data=False,
    )
    if raw_train.shape[0] == 0:
        raise SystemExit("El conjunto de train quedó vacío.")

    normalizer = features.fit_standardizer(raw_train)
    features.save_standardizer(models_dir(cfg) / "normalizer.json", normalizer)

    X_train, y_train, _ = build_feature_matrix(
        cfg,
        records,
        splits,
        "train",
        augment_data=True,
        normalizer=normalizer,
    )
    X_val, y_val, _ = build_feature_matrix(
        cfg,
        records,
        splits,
        "val",
        augment_data=False,
        normalizer=normalizer,
    )
    if X_val.shape[0] == 0:
        raise SystemExit("El conjunto de validación quedó vacío.")
    validate_training_classes(y_train, class_names)

    print(
        f"Train normalizado: {X_train.shape[0]} muestras, "
        f"{X_train.shape[1]} características."
    )
    print(f"Validación normalizada: {X_val.shape[0]} muestras.")
    return PreparedData(
        cfg=cfg,
        splits=splits,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        normalizer=normalizer,
        class_names=class_names,
        split_counts=table,
    )


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Calcula accuracy, macro-F1 y métricas por clase."""
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
    )

    labels = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "precision": [float(value) for value in precision],
        "recall": [float(value) for value in recall],
        "f1": [float(value) for value in f1],
        "support": [int(value) for value in support],
        "confusion_matrix": matrix.tolist(),
    }


def measure_inference_ms(
    predict_fn: Callable[[np.ndarray], Any],
    X: np.ndarray,
    *,
    sync_fn: Callable[[], None] | None = None,
    repeats: int = 3,
) -> float:
    """Mide milisegundos de inferencia por muestra."""
    if X.shape[0] == 0:
        return 0.0
    predict_fn(X[:1])
    if sync_fn is not None:
        sync_fn()
    start = time.perf_counter()
    for _ in range(max(repeats, 1)):
        predict_fn(X)
    if sync_fn is not None:
        sync_fn()
    elapsed = time.perf_counter() - start
    return elapsed / (X.shape[0] * max(repeats, 1)) * 1000.0


def safe_log(
    run: Any | None,
    payload: dict[str, Any],
    *,
    step: int | None = None,
) -> None:
    """Registra en W&B sin interrumpir el entrenamiento si falla."""
    if run is None:
        return
    try:
        if step is None:
            run.log(payload)
        else:
            run.log(payload, step=step)
    except Exception as exc:  # pragma: no cover - depende de W&B
        print(f"Aviso: fallo al registrar en W&B: {exc}")


def log_per_class_table(
    run: Any | None,
    wandb_module: Any | None,
    metrics: dict[str, Any],
    class_names: Sequence[str],
) -> None:
    """Registra una tabla numérica con métricas por clase."""
    if run is None or wandb_module is None:
        return
    try:
        table = wandb_module.Table(
            columns=["clase", "precision", "recall", "f1", "soporte"]
        )
        for index, name in enumerate(class_names):
            table.add_data(
                name,
                metrics["precision"][index],
                metrics["recall"][index],
                metrics["f1"][index],
                metrics["support"][index],
            )
        run.log({"val/per_class": table})
    except Exception as exc:  # pragma: no cover - depende de W&B
        print(f"Aviso: no se pudo registrar la tabla por clase: {exc}")


def log_confusion_matrix(
    run: Any | None,
    wandb_module: Any | None,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
) -> None:
    """Registra solo la matriz numérica de validación, sin imágenes."""
    if run is None or wandb_module is None:
        return
    try:
        plot = wandb_module.plot.confusion_matrix(
            y_true=[int(value) for value in y_true],
            preds=[int(value) for value in y_pred],
            class_names=list(class_names),
        )
        run.log({"val/confusion_matrix": plot})
    except Exception as exc:  # pragma: no cover - depende de W&B
        print(f"Aviso: no se pudo registrar la matriz de confusión: {exc}")


def log_validation_report(
    run: Any | None,
    wandb_module: Any | None,
    data: PreparedData,
    metrics: dict[str, Any],
    y_pred: np.ndarray,
    train_seconds: float,
    inference_ms: float,
) -> None:
    """Registra métricas finales de validación, tiempos y matriz."""
    payload = {
        "val/accuracy": metrics["accuracy"],
        "val/macro_f1": metrics["macro_f1"],
        "train/seconds": train_seconds,
        "inference/ms_per_sample": inference_ms,
    }
    for index, name in enumerate(data.class_names):
        payload[f"val/precision_{name}"] = metrics["precision"][index]
        payload[f"val/recall_{name}"] = metrics["recall"][index]
        payload[f"val/f1_{name}"] = metrics["f1"][index]
    safe_log(run, payload)
    log_confusion_matrix(
        run,
        wandb_module,
        data.y_val,
        y_pred,
        data.class_names,
    )
    log_per_class_table(
        run,
        wandb_module,
        metrics,
        data.class_names,
    )


def build_ann_model(
    input_dim: int,
    hidden_sizes: Sequence[int],
    dropout: float,
    num_classes: int = len(TRAIN_CLASSES),
) -> Any:
    """Construye un MLP pequeño con ReLU y dropout opcional."""
    import torch.nn as nn

    layers: list[Any] = []
    previous = int(input_dim)
    for units in hidden_sizes:
        layers.append(nn.Linear(previous, int(units)))
        layers.append(nn.ReLU())
        if float(dropout) > 0.0:
            layers.append(nn.Dropout(float(dropout)))
        previous = int(units)
    layers.append(nn.Linear(previous, int(num_classes)))
    return nn.Sequential(*layers)


def hidden_sizes_from_params(params: dict[str, Any]) -> list[int]:
    """Deriva el tamaño de cada capa oculta desde los hiperparámetros."""
    layers = max(1, int(params["hidden_layers"]))
    units = max(1, int(params["hidden_units"]))
    return [units] * layers


def predict_proba_ann(
    model: Any,
    X: np.ndarray,
    *,
    device: str = "cpu",
) -> np.ndarray:
    """Devuelve probabilidades softmax que suman 1 por muestra."""
    import torch

    model.eval()
    tensor = torch.as_tensor(X, dtype=torch.float32, device=device)
    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)
    return probabilities.cpu().numpy()


def train_ann(
    cfg: dict[str, Any],
    data: PreparedData,
    params: dict[str, Any],
    *,
    run: Any | None = None,
    wandb_module: Any | None = None,
    device: str = "cpu",
) -> TrialResult:
    """Entrena la ANN con ciclo explícito y evalúa solo en validación."""
    import torch
    import torch.nn as nn

    lr = float(params["lr"])
    batch_size = max(1, int(params["batch_size"]))
    epochs = max(1, int(params["epochs"]))
    dropout = min(max(float(params["dropout"]), 0.0), 1.0)
    weight_decay = max(float(params["weight_decay"]), 0.0)
    hidden_sizes = hidden_sizes_from_params(params)

    model = build_ann_model(
        input_dim=data.X_train.shape[1],
        hidden_sizes=hidden_sizes,
        dropout=dropout,
        num_classes=len(data.class_names),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    X_train = torch.as_tensor(
        data.X_train, dtype=torch.float32, device=device
    )
    y_train = torch.as_tensor(data.y_train, dtype=torch.long, device=device)
    X_val = torch.as_tensor(data.X_val, dtype=torch.float32, device=device)
    y_val = torch.as_tensor(data.y_val, dtype=torch.long, device=device)

    early_cfg = cfg.get("ann", {}).get("early_stopping", {})
    early_enabled = bool(early_cfg.get("enabled", False))
    patience = max(1, int(early_cfg.get("patience", 1)))
    min_delta = float(early_cfg.get("min_delta", 0.0))
    best_val_loss = float("inf")
    best_state: dict[str, Any] | None = None
    bad_epochs = 0
    history: list[dict[str, float]] = []
    n_train = int(X_train.shape[0])

    start_time = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(n_train, device=device)
        total_loss = 0.0
        for start in range(0, n_train, batch_size):
            indices = permutation[start:start + batch_size]
            batch_x = X_train[indices]
            batch_y = y_train[indices]
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * int(indices.numel())
        train_loss = total_loss / max(n_train, 1)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val)
            val_loss = float(criterion(val_logits, y_val).item())
            val_pred = torch.argmax(val_logits, dim=1).cpu().numpy()
        metrics = classification_metrics(
            data.y_val,
            val_pred,
            data.class_names,
        )

        epoch_metrics = {
            "train/loss": train_loss,
            "val/loss": val_loss,
            "val/accuracy": metrics["accuracy"],
            "val/macro_f1": metrics["macro_f1"],
        }
        history.append({"epoch": float(epoch), **epoch_metrics})
        safe_log(run, epoch_metrics, step=epoch)

        if early_enabled:
            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    print(f"Early stopping en la época {epoch}.")
                    break

    train_seconds = time.perf_counter() - start_time
    if early_enabled and best_state is not None:
        model.load_state_dict(best_state)

    sync_fn = None
    if device == "cuda":
        sync_fn = torch.cuda.synchronize
    probabilities = predict_proba_ann(model, data.X_val, device=device)
    y_pred = probabilities.argmax(axis=1)
    metrics = classification_metrics(data.y_val, y_pred, data.class_names)
    inference_ms = measure_inference_ms(
        lambda matrix: predict_proba_ann(model, matrix, device=device),
        data.X_val,
        sync_fn=sync_fn,
    )
    log_validation_report(
        run,
        wandb_module,
        data,
        metrics,
        y_pred,
        train_seconds,
        inference_ms,
    )
    return TrialResult(
        params=dict(params),
        metrics=metrics,
        train_seconds=train_seconds,
        inference_ms_per_sample=inference_ms,
        history=history,
        model=model,
    )


def normalize_class_weight(value: Any) -> str | None:
    """Convierte 'none'/'balanced' desde YAML o W&B."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in ("", "none", "null"):
        return None
    if text == "balanced":
        return "balanced"
    raise ValueError(f"class_weight no soportado: {value}")


def normalize_gamma(value: Any) -> str | float | None:
    """Normaliza gamma solo para el kernel RBF."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in ("", "none", "null"):
        return None
    if text in ("scale", "auto"):
        return text
    return float(value)


def svm_probabilities(
    model: Any,
    X: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Devuelve una matriz de probabilidades con una columna por clase."""
    probabilities = model.predict_proba(X)
    full = np.zeros((X.shape[0], num_classes), dtype=np.float32)
    for column, label in enumerate(model.classes_):
        full[:, int(label)] = probabilities[:, column]
    return full


def train_svm(
    cfg: dict[str, Any],
    data: PreparedData,
    params: dict[str, Any],
    *,
    run: Any | None = None,
    wandb_module: Any | None = None,
) -> TrialResult:
    """Entrena la SVM y evalúa solo en validación."""
    from sklearn.svm import SVC

    kernel = str(params["kernel"]).strip().lower()
    if kernel not in ("linear", "rbf"):
        raise ValueError(f"Kernel no soportado: {kernel}")
    kwargs: dict[str, Any] = {
        "kernel": kernel,
        "C": float(params["C"]),
        "probability": True,
        "class_weight": normalize_class_weight(params.get("class_weight")),
    }
    if kernel == "rbf":
        gamma = normalize_gamma(params.get("gamma"))
        if gamma is not None:
            kwargs["gamma"] = gamma

    model = SVC(**kwargs)
    start_time = time.perf_counter()
    model.fit(data.X_train, data.y_train)
    train_seconds = time.perf_counter() - start_time

    probabilities = svm_probabilities(
        model,
        data.X_val,
        len(data.class_names),
    )
    y_pred = probabilities.argmax(axis=1)
    metrics = classification_metrics(data.y_val, y_pred, data.class_names)
    inference_ms = measure_inference_ms(
        lambda matrix: svm_probabilities(
            model,
            matrix,
            len(data.class_names),
        ),
        data.X_val,
    )
    log_validation_report(
        run,
        wandb_module,
        data,
        metrics,
        y_pred,
        train_seconds,
        inference_ms,
    )
    return TrialResult(
        params=dict(params),
        metrics=metrics,
        train_seconds=train_seconds,
        inference_ms_per_sample=inference_ms,
        history=[],
        model=model,
    )


_WANDB_CHECKED = False
_WANDB_MODULE: Any | None = None


def _import_wandb() -> Any | None:
    """Importa W&B una sola vez; si falta, continúa con CSV local."""
    global _WANDB_CHECKED, _WANDB_MODULE
    if not _WANDB_CHECKED:
        _WANDB_CHECKED = True
        try:
            import wandb
        except Exception as exc:  # pragma: no cover - depende del entorno
            print(f"Aviso: W&B no está disponible ({exc}). Se usará CSV.")
        else:
            _WANDB_MODULE = wandb
    return _WANDB_MODULE


def _start_wandb_run(
    cfg: dict[str, Any],
    model: str,
    run_name: str,
    params: dict[str, Any] | None,
    mode: str,
) -> tuple[Any | None, Any | None]:
    """Inicia una corrida W&B; si falla, devuelve (None, None)."""
    if mode == "disabled":
        return None, None
    wandb_module = _import_wandb()
    if wandb_module is None:
        return None, None
    wandb_cfg = cfg["wandb"]
    kwargs: dict[str, Any] = {
        "project": wandb_cfg["project"],
        "group": wandb_cfg["groups"][model],
        "name": run_name,
        "mode": mode,
    }
    entity = wandb_cfg.get("entity")
    if entity:
        kwargs["entity"] = entity
    if params is not None:
        kwargs["config"] = to_python(params)
    try:
        return wandb_module, wandb_module.init(**kwargs)
    except Exception as exc:  # pragma: no cover - depende de la red
        print(f"Aviso: no se pudo iniciar W&B ({exc}). Se usará CSV.")
        return None, None


def _finish_wandb_run(run: Any | None) -> None:
    """Finaliza la corrida W&B sin propagar errores."""
    if run is None:
        return
    try:
        run.finish()
    except Exception as exc:  # pragma: no cover - depende de W&B
        print(f"Aviso: fallo al cerrar W&B: {exc}")


def _wandb_params(
    wandb_module: Any,
    defaults: dict[str, Any],
) -> dict[str, Any]:
    """Lee los hiperparámetros inyectados por el agente de W&B."""
    try:
        raw = dict(wandb_module.config)
    except Exception:  # pragma: no cover - depende de W&B
        raw = {}
    return merge_defaults(defaults, raw)


def _name_value(value: Any) -> str:
    """Hace legible un valor dentro de un nombre de corrida."""
    text = str(value).strip().replace(" ", "")
    return text.replace("/", "-") or "none"


def build_run_name(model: str, params: dict[str, Any]) -> str:
    """Construye un nombre de corrida legible a partir de los parámetros."""
    if model == "ann":
        return (
            "ann-h{layers}x{units}-lr{lr}-bs{batch}-ep{epochs}"
            .format(
                layers=params.get("hidden_layers"),
                units=params.get("hidden_units"),
                lr=_name_value(params.get("lr")),
                batch=params.get("batch_size"),
                epochs=params.get("epochs"),
            )
        )
    return "svm-{kernel}-C{c}-g{gamma}-cw{cw}".format(
        kernel=_name_value(params.get("kernel")),
        c=_name_value(params.get("C")),
        gamma=_name_value(params.get("gamma")),
        cw=_name_value(params.get("class_weight")),
    )


def sweep_csv_path(cfg: dict[str, Any], model: str) -> Path:
    """Ruta del CSV local de métricas del barrido."""
    return models_dir(cfg) / f"sweep_{model}.csv"


def append_sweep_row(path: str | Path, row: dict[str, Any]) -> None:
    """Agrega una fila al CSV local, creando el encabezado si hace falta."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    exists = destination.exists()
    with destination.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({name: row.get(name, "") for name in CSV_FIELDS})


def build_sweep_row(
    model: str,
    sweep_id: str,
    run_name: str,
    result: TrialResult,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Convierte un resultado en una fila serializable del CSV."""
    per_class = {
        name: {
            "precision": result.metrics["precision"][index],
            "recall": result.metrics["recall"][index],
            "f1": result.metrics["f1"][index],
            "soporte": result.metrics["support"][index],
        }
        for index, name in enumerate(class_names)
    }
    return {
        "sweep_id": sweep_id,
        "model": model,
        "run_name": run_name,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "val_accuracy": f"{result.metrics['accuracy']:.8f}",
        "val_macro_f1": f"{result.metrics['macro_f1']:.8f}",
        "train_seconds": f"{result.train_seconds:.6f}",
        "inference_ms_per_sample": (
            f"{result.inference_ms_per_sample:.6f}"
        ),
        "params_json": json.dumps(
            to_python(result.params), sort_keys=True
        ),
        "per_class_json": json.dumps(per_class, sort_keys=True),
        "confusion_matrix_json": json.dumps(
            result.metrics["confusion_matrix"]
        ),
    }


def run_ann_trial(
    *,
    cfg: dict[str, Any],
    data: PreparedData,
    sweep_id: str,
    wandb_mode: str = "online",
    params: dict[str, Any] | None = None,
    record_csv: bool = True,
) -> TrialResult:
    """Ejecuta una corrida ANN y, en sweep, lee wandb.config."""
    defaults = dict(cfg["ann"]["defaults"])
    merged = merge_defaults(defaults, params) if params is not None else None
    run_name = (
        build_run_name("ann", merged)
        if merged is not None
        else f"ann-{sweep_id}-trial"
    )
    wandb_module, run = _start_wandb_run(
        cfg,
        "ann",
        run_name,
        params,
        wandb_mode,
    )

    if merged is None:
        if run is not None and wandb_module is not None:
            merged = _wandb_params(wandb_module, defaults)
        else:
            merged = sample_param_set(
                cfg["sweep"]["ann"],
                np.random.default_rng(),
            )
    merged = merge_defaults(defaults, merged)
    if run is not None:
        run_name = build_run_name("ann", merged)
        try:
            run.name = run_name
            run.config.update(merged)
        except Exception:  # pragma: no cover - depende de W&B
            pass

    try:
        result = train_ann(
            cfg,
            data,
            merged,
            run=run,
            wandb_module=wandb_module,
            device=select_device(cfg),
        )
    finally:
        _finish_wandb_run(run)

    if record_csv:
        append_sweep_row(
            sweep_csv_path(cfg, "ann"),
            build_sweep_row(
                "ann",
                sweep_id,
                run_name,
                result,
                data.class_names,
            ),
        )
    return result


def run_svm_trial(
    *,
    cfg: dict[str, Any],
    data: PreparedData,
    sweep_id: str,
    wandb_mode: str = "online",
    params: dict[str, Any] | None = None,
    record_csv: bool = True,
) -> TrialResult:
    """Ejecuta una corrida SVM y, en sweep, lee wandb.config."""
    defaults = dict(cfg["svm"]["defaults"])
    merged = merge_defaults(defaults, params) if params is not None else None
    run_name = (
        build_run_name("svm", merged)
        if merged is not None
        else f"svm-{sweep_id}-trial"
    )
    wandb_module, run = _start_wandb_run(
        cfg,
        "svm",
        run_name,
        params,
        wandb_mode,
    )

    if merged is None:
        if run is not None and wandb_module is not None:
            merged = _wandb_params(wandb_module, defaults)
        else:
            merged = sample_param_set(
                cfg["sweep"]["svm"],
                np.random.default_rng(),
            )
    merged = merge_defaults(defaults, merged)
    if run is not None:
        run_name = build_run_name("svm", merged)
        try:
            run.name = run_name
            run.config.update(merged)
        except Exception:  # pragma: no cover - depende de W&B
            pass

    try:
        result = train_svm(
            cfg,
            data,
            merged,
            run=run,
            wandb_module=wandb_module,
        )
    finally:
        _finish_wandb_run(run)

    if record_csv:
        append_sweep_row(
            sweep_csv_path(cfg, "svm"),
            build_sweep_row(
                "svm",
                sweep_id,
                run_name,
                result,
                data.class_names,
            ),
        )
    return result


def _sample_value(spec: dict[str, Any], rng: np.random.Generator) -> Any:
    """Muestrea un valor de una especificación tipo W&B."""
    if "values" in spec:
        values = list(spec["values"])
        if not values:
            raise ValueError("La lista 'values' no puede estar vacía")
        return values[int(rng.integers(0, len(values)))]

    distribution = str(spec.get("distribution", "")).strip().lower()
    if distribution == "uniform":
        return float(rng.uniform(float(spec["min"]), float(spec["max"])))
    if distribution == "log_uniform_values":
        low = math.log(float(spec["min"]))
        high = math.log(float(spec["max"]))
        return float(math.exp(float(rng.uniform(low, high))))
    if distribution == "int_uniform":
        return int(rng.integers(int(spec["min"]), int(spec["max"]) + 1))
    if distribution == "q_uniform":
        value = float(rng.uniform(float(spec["min"]), float(spec["max"])))
        step = float(spec.get("q", 1.0))
        return float(round(value / step) * step)
    if distribution == "normal":
        return float(rng.normal(float(spec["mu"]), float(spec["sigma"])))
    if distribution == "constant":
        return to_python(spec["value"])
    raise ValueError(f"Distribución no soportada: {spec}")


def sample_param_set(
    spec: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Muestrea una combinación completa de hiperparámetros."""
    parameters = spec.get("parameters", {})
    return {
        key: to_python(_sample_value(param, rng))
        for key, param in parameters.items()
    }


def _grid_param_sets(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Genera el producto cartesiano de un espacio grid."""
    parameters = spec.get("parameters", {})
    keys = list(parameters)
    value_lists: list[list[Any]] = []
    for key in keys:
        param = parameters[key]
        if "values" not in param:
            raise ValueError(f"grid requiere 'values' en {key}")
        value_lists.append(list(param["values"]))
    if not keys:
        return [{}]
    return [
        {key: to_python(value) for key, value in zip(keys, values)}
        for values in itertools.product(*value_lists)
    ]


def generate_trial_params(
    cfg: dict[str, Any],
    model: str,
    count: int | None,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Genera las combinaciones locales de un barrido."""
    spec = cfg["sweep"][model]
    method = str(spec.get("method", "random")).strip().lower()
    if method == "grid":
        candidates = _grid_param_sets(spec)
        return candidates if count is None else candidates[:count]
    if count is None:
        raise ValueError("count es obligatorio para métodos no-grid")

    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    attempts = 0
    limit = max(count * 20, 20)
    while len(results) < count and attempts < limit:
        params = sample_param_set(spec, rng)
        key = param_key(params)
        attempts += 1
        if key in seen:
            continue
        seen.add(key)
        results.append(params)
    while len(results) < count:
        results.append(sample_param_set(spec, rng))
    return results


def param_key(params: dict[str, Any]) -> str:
    """Clave estable para comparar combinaciones de hiperparámetros."""
    return json.dumps(to_python(params), sort_keys=True, default=str)


def read_sweep_rows(
    cfg: dict[str, Any],
    model: str,
    sweep_id: str,
) -> list[dict[str, str]]:
    """Lee las filas locales de un barrido concreto."""
    path = sweep_csv_path(cfg, model)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [
        row for row in rows
        if row.get("sweep_id") == sweep_id
    ]


def existing_param_keys(
    cfg: dict[str, Any],
    model: str,
    sweep_id: str,
) -> set[str]:
    """Devuelve las combinaciones ya completadas de un barrido."""
    keys: set[str] = set()
    for row in read_sweep_rows(cfg, model, sweep_id):
        raw = row.get("params_json")
        if not raw:
            continue
        try:
            keys.add(param_key(json.loads(raw)))
        except json.JSONDecodeError:
            continue
    return keys


def run_local_trials(
    cfg: dict[str, Any],
    model: str,
    data: PreparedData,
    sweep_id: str,
    count: int | None,
    wandb_mode: str = "disabled",
) -> int:
    """Ejecuta pruebas locales y guarda sus métricas en CSV."""
    rng = np.random.default_rng(int(cfg["seed"]))
    candidates = generate_trial_params(cfg, model, count, rng)
    existing = existing_param_keys(cfg, model, sweep_id)
    executed = 0
    for params in candidates:
        key = param_key(params)
        if key in existing:
            continue
        if model == "ann":
            run_ann_trial(
                cfg=cfg,
                data=data,
                sweep_id=sweep_id,
                wandb_mode=wandb_mode,
                params=params,
            )
        else:
            run_svm_trial(
                cfg=cfg,
                data=data,
                sweep_id=sweep_id,
                wandb_mode=wandb_mode,
                params=params,
            )
        existing.add(key)
        executed += 1
        if count is not None and executed >= count:
            break
    return executed


def _try_wandb_sweep(
    cfg: dict[str, Any],
    model: str,
    data: PreparedData,
    mode: str,
    count: int | None,
) -> tuple[str | None, bool]:
    """Intenta ejecutar el barrido con wandb.sweep y wandb.agent."""
    wandb_module = _import_wandb()
    if wandb_module is None or mode == "disabled":
        return None, False

    spec = cfg["sweep"][model]
    sweep_cfg = {
        key: to_python(spec[key])
        for key in ("method", "metric", "parameters")
        if key in spec
    }
    kwargs: dict[str, Any] = {"project": cfg["wandb"]["project"]}
    entity = cfg["wandb"].get("entity")
    if entity:
        kwargs["entity"] = entity
    try:
        sweep_id = wandb_module.sweep(sweep_cfg, **kwargs)
    except Exception as exc:  # pragma: no cover - depende de la red
        print(f"Aviso: no se pudo crear el sweep de W&B: {exc}")
        return None, False

    trial_fn = functools.partial(
        run_ann_trial if model == "ann" else run_svm_trial,
        cfg=cfg,
        data=data,
        sweep_id=sweep_id,
        wandb_mode=mode,
    )
    agent_kwargs: dict[str, Any] = {"project": cfg["wandb"]["project"]}
    if entity:
        agent_kwargs["entity"] = entity
    if count is not None:
        agent_kwargs["count"] = count
    try:
        wandb_module.agent(sweep_id, function=trial_fn, **agent_kwargs)
        return sweep_id, True
    except Exception as exc:  # pragma: no cover - depende de la red
        print(f"Aviso: el agente de W&B falló: {exc}")
        return sweep_id, False


def select_best_trial(
    cfg: dict[str, Any],
    model: str,
    sweep_id: str,
) -> dict[str, Any]:
    """Selecciona el mejor trial por val/macro_f1, nunca por test."""
    rows = read_sweep_rows(cfg, model, sweep_id)
    if not rows:
        raise SystemExit(
            f"No hay resultados para el sweep {sweep_id} en "
            f"{sweep_csv_path(cfg, model)}"
        )
    best_row = max(rows, key=lambda row: float(row["val_macro_f1"]))
    return {
        "model": model,
        "sweep_id": sweep_id,
        "run_name": best_row["run_name"],
        "params": json.loads(best_row["params_json"]),
        "metrics": {
            "val_accuracy": float(best_row["val_accuracy"]),
            "val_macro_f1": float(best_row["val_macro_f1"]),
            "train_seconds": float(best_row["train_seconds"]),
            "inference_ms_per_sample": float(
                best_row["inference_ms_per_sample"]
            ),
        },
        "per_class": json.loads(best_row["per_class_json"]),
        "confusion_matrix": json.loads(
            best_row["confusion_matrix_json"]
        ),
    }


def save_best_config(
    cfg: dict[str, Any],
    model: str,
    best: dict[str, Any],
) -> Path:
    """Escribe models/best_<modelo>.yaml con la mejor configuración."""
    path = models_dir(cfg) / f"best_{model}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(
            to_python(best),
            handle,
            sort_keys=False,
            allow_unicode=True,
        )
    return path


def run_sweep(
    cfg: dict[str, Any],
    model: str,
    data: PreparedData,
    wandb_mode: str,
    count: int | None,
) -> dict[str, Any]:
    """Ejecuta un barrido con W&B o con respaldo local y guarda el mejor."""
    sweep_id: str | None = None
    completed = False
    # Los sweeps de W&B necesitan el controlador remoto. En offline se hace
    # la búsqueda local y cada trial registra su corrida con wandb offline.
    if wandb_mode == "online":
        sweep_id, completed = _try_wandb_sweep(
            cfg,
            model,
            data,
            wandb_mode,
            count,
        )
    if sweep_id is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        sweep_id = f"local-{model}-{stamp}"

    existing = len(existing_param_keys(cfg, model, sweep_id))
    remaining = None if count is None else max(count - existing, 0)
    if not completed or (remaining is not None and remaining > 0):
        local_mode = "offline" if wandb_mode == "offline" else "disabled"
        run_local_trials(
            cfg,
            model,
            data,
            sweep_id,
            remaining,
            wandb_mode=local_mode,
        )

    best = select_best_trial(cfg, model, sweep_id)
    path = save_best_config(cfg, model, best)
    print(
        f"Mejor {model.upper()} por val/macro_f1: "
        f"{best['metrics']['val_macro_f1']:.4f}"
    )
    print(yaml.safe_dump(best["params"], sort_keys=False, allow_unicode=True))
    print(f"Guardado en {path}")
    return best


def load_best_params(
    cfg: dict[str, Any],
    model: str,
) -> dict[str, Any]:
    """Carga los hiperparámetros de models/best_<modelo>.yaml."""
    path = models_dir(cfg) / f"best_{model}.yaml"
    if not path.exists():
        raise SystemExit(
            f"No existe {path}. Ejecuta primero un barrido para {model}."
        )
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    params = payload.get("params") if isinstance(payload, dict) else None
    if not isinstance(params, dict):
        raise SystemExit(f"{path} no contiene una sección 'params' válida.")
    return params


def save_ann_artifact(
    cfg: dict[str, Any],
    data: PreparedData,
    params: dict[str, Any],
    model: Any,
) -> Path:
    """Guarda pesos y metadatos de la ANN para la demo."""
    import torch

    path = models_dir(cfg) / "ann.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },
        "input_dim": int(data.X_train.shape[1]),
        "hidden_sizes": hidden_sizes_from_params(params),
        "dropout": float(params["dropout"]),
        "classes": list(data.class_names),
        "normalizer": "normalizer.json",
    }
    torch.save(payload, path)
    return path


def save_svm_artifact(
    cfg: dict[str, Any],
    model: Any,
) -> Path:
    """Guarda el clasificador SVM para la demo."""
    import joblib

    path = models_dir(cfg) / "svm.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def save_effective_config(
    cfg: dict[str, Any],
    model: str,
    params: dict[str, Any],
) -> Path:
    """Guarda una copia de la configuración y los parámetros efectivos."""
    path = models_dir(cfg) / f"config_{model}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(cfg)
    payload["effective_params"] = to_python(params)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(
            to_python(payload),
            handle,
            sort_keys=False,
            allow_unicode=True,
        )
    return path


def run_final(
    cfg: dict[str, Any],
    model: str,
    data: PreparedData,
) -> None:
    """Entrena con la mejor configuración y persiste los artefactos."""
    params = load_best_params(cfg, model)
    if model == "ann":
        result = train_ann(
            cfg,
            data,
            params,
            device=select_device(cfg),
        )
        artifact = save_ann_artifact(cfg, data, params, result.model)
    else:
        result = train_svm(cfg, data, params)
        artifact = save_svm_artifact(cfg, result.model)
    config_path = save_effective_config(cfg, model, params)
    print(
        f"{model.upper()} final: val/accuracy="
        f"{result.metrics['accuracy']:.4f}, "
        f"val/macro_f1={result.metrics['macro_f1']:.4f}"
    )
    print(f"Modelo guardado en {artifact}")
    print(f"Configuración guardada en {config_path}")


def run_single(
    cfg: dict[str, Any],
    model: str,
    data: PreparedData,
    wandb_mode: str,
) -> TrialResult:
    """Entrena una sola corrida con los valores por defecto."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if model == "ann":
        params = dict(cfg["ann"]["defaults"])
        result = run_ann_trial(
            cfg=cfg,
            data=data,
            sweep_id=f"single-{stamp}",
            wandb_mode=wandb_mode,
            params=params,
            record_csv=False,
        )
    else:
        params = dict(cfg["svm"]["defaults"])
        result = run_svm_trial(
            cfg=cfg,
            data=data,
            sweep_id=f"single-{stamp}",
            wandb_mode=wandb_mode,
            params=params,
            record_csv=False,
        )
    print(
        f"{model.upper()} single: val/accuracy="
        f"{result.metrics['accuracy']:.4f}, "
        f"val/macro_f1={result.metrics['macro_f1']:.4f}"
    )
    return result


def resolve_sweep_count(
    cfg: dict[str, Any],
    model: str,
    count_arg: int | None,
) -> int | None:
    """Resuelve --count o el valor de config para cada modelo."""
    if count_arg is not None:
        if count_arg < 1:
            raise SystemExit("--count debe ser mayor o igual a 1.")
        return int(count_arg)
    value = cfg.get("sweep", {}).get("count", {}).get(model)
    if value is None:
        return None
    if int(value) < 1:
        raise SystemExit(f"sweep.count.{model} debe ser >= 1 o null.")
    return int(value)


def build_parser() -> argparse.ArgumentParser:
    """Construye la CLI de entrenamiento."""
    parser = argparse.ArgumentParser(
        description="Entrena ANN y SVM para HPC vs Big Data.",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Ruta del archivo de configuración YAML.",
    )
    parser.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        default="ann",
        help="Modelo a entrenar.",
    )
    parser.add_argument(
        "--mode",
        choices=("single", "sweep", "final"),
        default="single",
        help="Tipo de ejecución.",
    )
    parser.add_argument(
        "--wandb",
        choices=WANDB_MODES,
        default=None,
        help="Modo de W&B; por defecto, config.yaml.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="Número de corridas del barrido.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Punto de entrada de train.py."""
    args = build_parser().parse_args(argv)
    cfg = features.load_config(args.config)
    set_seeds(int(cfg["seed"]))
    wandb_mode = args.wandb or cfg.get("wandb", {}).get("mode", "disabled")
    if wandb_mode not in WANDB_MODES:
        raise SystemExit(f"Modo W&B inválido: {wandb_mode}")

    models = ["ann", "svm"] if args.model == "all" else [args.model]
    print(
        f"Config={args.config} modelo={args.model} "
        f"modo={args.mode} wandb={wandb_mode}"
    )
    data = build_prepared_data(cfg)

    if args.mode == "sweep":
        for model in models:
            count = resolve_sweep_count(cfg, model, args.count)
            run_sweep(cfg, model, data, wandb_mode, count)
    elif args.mode == "final":
        for model in models:
            run_final(cfg, model, data)
    else:
        for model in models:
            run_single(cfg, model, data, wandb_mode)


if __name__ == "__main__":
    main()
