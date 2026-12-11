"""Extracción, partición y aumento de parches de pecho.

El módulo puede importarse desde otros scripts o ejecutarse como CLI:

    python features.py {crops|split|augment|all} [--config config.yaml]
                       [--overwrite]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import zlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

# Índices COCO de los hombros izquierdo y derecho.
SHOULDER_KEYPOINTS = (5, 6)

# Histograma HSV: 18 bins de tono por 8 bins de saturación.
HIST_H_BINS = 18
HIST_S_BINS = 8
HIST_SIZE = HIST_H_BINS * HIST_S_BINS
HSV_H_PERIOD = 180
HSV_MAX_VALUE = 255

# Etiquetas y colores BGR usados en las imágenes de depuración.
LABEL_HPC = "hpc"
LABEL_BIGDATA = "bigdata"
REVIEW_LABEL = "revisar"
DEBUG_COLORS = {
    LABEL_HPC: (255, 0, 255),
    LABEL_BIGDATA: (128, 128, 0),
    REVIEW_LABEL: (0, 0, 255),
}
DEBUG_THICKNESS = 2
DEBUG_FONT_SCALE = 0.5
DEBUG_TEXT_OFFSET = 4

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Constantes internas de procesamiento.
MID_GRAY = 128.0
GAUSSIAN_KSIZE = (3, 3)
MAX_UINT8 = 255.0
NORMALIZER_EPS = 1e-8

_AUG_SUFFIX_RE = re.compile(r"_aug\d+$")
_INDEX_SUFFIX_RE = re.compile(r"_\d+$")


def load_config(path: str | Path) -> dict[str, Any]:
    """Carga un YAML y resuelve sus rutas relativas al archivo de config.

    Las claves ``paths.input_dir`` y ``paths.output_dir`` quedan como rutas
    absolutas para que las etapas funcionen desde cualquier directorio.
    """
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise TypeError(
            f"El archivo {config_path} no contiene un YAML válido"
        )

    base_dir = config_path.parent
    paths = config.get("paths")
    if not isinstance(paths, dict):
        raise TypeError(f"El archivo {config_path} no define 'paths'")
    for key, value in paths.items():
        resolved = Path(value).expanduser()
        if not resolved.is_absolute():
            resolved = base_dir / resolved
        paths[key] = str(resolved)
    return config


def chest_patch_box(
    img_shape: tuple[int, ...],
    keypoints_xy: np.ndarray,
    keypoints_conf: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[int, int, int, int] | None:
    """Calcula el recorte rectangular del pecho a partir de los hombros.

    Devuelve ``(x1, y1, x2, y2)`` recortado a los límites de la imagen, o
    ``None`` si los hombros no son fiables o el parche es demasiado pequeño.
    """
    points = np.asarray(keypoints_xy, dtype=float)
    if points.ndim != 2 or points.shape[0] <= max(SHOULDER_KEYPOINTS):
        return None
    if points.shape[1] < 2:
        return None

    confidences = np.asarray(keypoints_conf, dtype=float).reshape(-1)
    if confidences.size <= max(SHOULDER_KEYPOINTS):
        return None

    shoulder_idx = list(SHOULDER_KEYPOINTS)
    shoulders = points[shoulder_idx, :2]
    shoulder_conf = confidences[shoulder_idx]
    if not np.all(np.isfinite(shoulders)):
        return None
    if not np.all(np.isfinite(shoulder_conf)):
        return None
    if np.any(shoulder_conf < float(cfg["detector"]["min_shoulder_conf"])):
        return None

    shoulder_width = float(np.linalg.norm(shoulders[1] - shoulders[0]))
    if not np.isfinite(shoulder_width):
        return None
    if shoulder_width < float(cfg["detector"]["min_shoulder_px"]):
        return None

    patch_cfg = cfg["patch"]
    center_x = float(shoulders[:, 0].mean())
    center_y = float(shoulders[:, 1].mean())
    y_top = center_y + float(patch_cfg["y_offset_factor"]) * shoulder_width
    width = float(patch_cfg["width_factor"]) * shoulder_width
    height = float(patch_cfg["height_factor"]) * shoulder_width

    image_height, image_width = img_shape[:2]
    x1 = round(center_x - width / 2.0)
    x2 = round(center_x + width / 2.0)
    y1 = round(y_top)
    y2 = round(y_top + height)

    x1 = min(max(x1, 0), image_width)
    x2 = min(max(x2, 0), image_width)
    y1 = min(max(y1, 0), image_height)
    y2 = min(max(y2, 0), image_height)

    min_side = int(patch_cfg["min_side_px"])
    if x2 - x1 < min_side or y2 - y1 < min_side:
        return None
    return x1, y1, x2, y2


def _fraction_in_range(
    hsv_img: np.ndarray,
    lower: list[int],
    upper: list[int],
) -> float:
    """Devuelve la fracción de píxeles dentro de un rango HSV."""
    lower_arr = np.asarray(lower, dtype=np.uint8)
    upper_arr = np.asarray(upper, dtype=np.uint8)
    mask = cv2.inRange(hsv_img, lower_arr, upper_arr)
    if mask.size == 0:
        return 0.0
    return float(np.count_nonzero(mask)) / float(mask.size)


def hsv_label(crop: np.ndarray, cfg: dict[str, Any]) -> str:
    """Etiqueta un parche como ``hpc``, ``bigdata`` o ``revisar``.

    Gana la clase con mayor fracción de píxeles en su rango HSV solo si
    alcanza ``color.min_frac`` y la otra clase queda por debajo de ese mínimo.
    """
    if crop is None or crop.size == 0:
        return REVIEW_LABEL

    hsv_img = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    color_cfg = cfg["color"]
    fractions: dict[str, float] = {}
    for name, limits in color_cfg["ranges"].items():
        fractions[name] = _fraction_in_range(
            hsv_img,
            limits["lo"],
            limits["hi"],
        )

    min_frac = float(color_cfg["min_frac"])
    hpc_frac = fractions.get(LABEL_HPC, 0.0)
    bigdata_frac = fractions.get(LABEL_BIGDATA, 0.0)

    if hpc_frac >= min_frac and bigdata_frac < min_frac:
        return LABEL_HPC
    if bigdata_frac >= min_frac and hpc_frac < min_frac:
        return LABEL_BIGDATA
    return REVIEW_LABEL


def extract(crop: np.ndarray) -> np.ndarray:
    """Extrae un histograma HSV 2D normalizado y aplanado (144 valores)."""
    hsv_img = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist(
        [hsv_img],
        [0, 1],
        None,
        [HIST_H_BINS, HIST_S_BINS],
        [0, HSV_H_PERIOD, 0, HSV_MAX_VALUE + 1],
    )
    histogram = histogram.astype(np.float32)
    total = float(histogram.sum())
    if total > 0.0:
        histogram /= total
    return histogram.reshape(HIST_SIZE)


def list_images(directory: str | Path) -> list[Path]:
    """Lista las imágenes de una carpeta en orden alfabético."""
    return _image_files(Path(directory))


def load_image(path: str | Path) -> np.ndarray:
    """Lee una imagen BGR desde disco y falla con un mensaje claro."""
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(f"No se pudo leer la imagen: {path}")
    return image


def fit_standardizer(features_matrix: np.ndarray) -> dict[str, Any]:
    """Calcula media y desviación estándar por característica."""
    matrix = np.asarray(features_matrix, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError("fit_standardizer espera una matriz no vacía")
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std = np.where(std < NORMALIZER_EPS, 1.0, std)
    return {
        "mean": mean.astype(float).tolist(),
        "std": std.astype(float).tolist(),
        "feature_size": int(matrix.shape[1]),
    }


def apply_standardizer(
    features_matrix: np.ndarray,
    normalizer: dict[str, Any],
) -> np.ndarray:
    """Estandariza una matriz con la media y desviación guardadas."""
    matrix = np.asarray(features_matrix, dtype=np.float32)
    mean = np.asarray(normalizer["mean"], dtype=np.float32)
    std = np.asarray(normalizer["std"], dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != mean.size:
        raise ValueError("La matriz no coincide con el normalizador")
    std = np.where(std < NORMALIZER_EPS, 1.0, std)
    return (matrix - mean) / std


def save_standardizer(path: str | Path, normalizer: dict[str, Any]) -> None:
    """Guarda un normalizador en JSON."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(normalizer, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def load_standardizer(path: str | Path) -> dict[str, Any]:
    """Carga un normalizador guardado en JSON."""
    with Path(path).open("r", encoding="utf-8") as handle:
        normalizer = json.load(handle)
    if not isinstance(normalizer, dict) or "mean" not in normalizer:
        raise ValueError(f"Normalizador inválido: {path}")
    if "std" not in normalizer:
        raise ValueError(f"Normalizador inválido: {path}")
    return normalizer


def resize_patch(crop: np.ndarray, out_size: int) -> np.ndarray:
    """Redimensiona un parche a ``out_size`` x ``out_size`` píxeles."""
    height, width = crop.shape[:2]
    if height == out_size and width == out_size:
        return crop.copy()
    if width > out_size or height > out_size:
        interpolation = cv2.INTER_AREA
    else:
        interpolation = cv2.INTER_LINEAR
    return cv2.resize(
        crop,
        (out_size, out_size),
        interpolation=interpolation,
    )


def augment(
    img: np.ndarray,
    rng: np.random.Generator,
    cfg: dict[str, Any],
) -> np.ndarray:
    """Aplica aumentos geométricos y fotométricos a una imagen BGR.

    Mantiene la forma y el tipo de dato de la entrada. Un mismo ``rng``
    produce exactamente el mismo resultado para una misma configuración.
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("augment espera una imagen BGR de 3 canales")
    if img.shape[0] == 0 or img.shape[1] == 0:
        return img.copy()

    aug_cfg = cfg["augment"]
    working = np.clip(img, 0, MAX_UINT8).astype(np.uint8)
    height, width = working.shape[:2]

    rotation = float(aug_cfg["rotation_deg"])
    angle = float(rng.uniform(-rotation, rotation))
    scale = float(rng.uniform(*aug_cfg["scale"]))
    translate_frac = float(aug_cfg["translate_frac"])
    translate_x = float(rng.uniform(-translate_frac, translate_frac)) * width
    translate_y = float(rng.uniform(-translate_frac, translate_frac)) * height

    matrix = cv2.getRotationMatrix2D(
        (width / 2.0, height / 2.0),
        angle,
        scale,
    )
    matrix[0, 2] += translate_x
    matrix[1, 2] += translate_y
    working = cv2.warpAffine(
        working,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )

    if rng.random() < float(aug_cfg["flip_p"]):
        working = cv2.flip(working, 1)

    brightness = float(rng.uniform(*aug_cfg["brightness"]))
    contrast = float(rng.uniform(*aug_cfg["contrast"]))
    working_float = working.astype(np.float32)
    working_float = (working_float - MID_GRAY) * contrast + MID_GRAY
    working_float *= brightness

    gains = rng.uniform(*aug_cfg["channel_gain"], size=3)
    working_float *= gains.reshape(1, 1, 3)
    working = np.clip(working_float, 0, MAX_UINT8).astype(np.uint8)

    hue_shift = int(aug_cfg["hue_shift"])
    hue_delta = 0
    if hue_shift > 0:
        hue_delta = int(rng.integers(-hue_shift, hue_shift + 1))
    saturation = float(rng.uniform(*aug_cfg["saturation"]))
    if hue_delta != 0 or saturation != 1.0:
        hsv_img = cv2.cvtColor(working, cv2.COLOR_BGR2HSV)
        hue, sat, value = cv2.split(hsv_img)
        if hue_delta != 0:
            shifted = hue.astype(np.int16) + hue_delta
            hue = np.mod(shifted, HSV_H_PERIOD).astype(np.uint8)
        sat_float = sat.astype(np.float32) * saturation
        sat = np.clip(sat_float, 0, MAX_UINT8).astype(np.uint8)
        working = cv2.cvtColor(
            cv2.merge((hue, sat, value)),
            cv2.COLOR_HSV2BGR,
        )

    sigma = float(rng.uniform(*aug_cfg["noise_sigma"]))
    if sigma > 0.0:
        noise = rng.normal(0.0, sigma, working.shape)
        noisy = working.astype(np.float32) + noise
        working = np.clip(noisy, 0, MAX_UINT8).astype(np.uint8)

    if rng.random() < float(aug_cfg["blur_p"]):
        working = cv2.GaussianBlur(working, GAUSSIAN_KSIZE, 0)

    return working.astype(img.dtype, copy=False)


def group_of(path: str | Path) -> str:
    """Devuelve la foto de origen de un recorte o de una copia aumentada."""
    stem = Path(path).stem
    stem = _AUG_SUFFIX_RE.sub("", stem)
    return _INDEX_SUFFIX_RE.sub("", stem)


def _to_numpy(value: Any) -> np.ndarray | None:
    """Convierte tensores de Ultralytics a arreglos de NumPy."""
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _write_image(
    path: Path,
    image: np.ndarray,
    overwrite: bool,
) -> bool:
    """Escribe una imagen si no existe o si se permite sobrescribir."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        return False
    if not cv2.imwrite(str(path), image):
        raise OSError(f"No se pudo escribir la imagen: {path}")
    return True


def _copy_file(source: Path, destination: Path, overwrite: bool) -> bool:
    """Copia un archivo si no existe o si se permite sobrescribir."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        return False
    shutil.copy2(source, destination)
    return True


def _write_json(path: Path, payload: dict[str, Any], overwrite: bool) -> bool:
    """Escribe un JSON indentado si no existe o si se permite sobrescribir."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        return False
    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            payload,
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")
    return True


def _input_images(directory: Path) -> list[Path]:
    """Lista imágenes de entrada en orden alfabético, recursivamente."""
    if not directory.is_dir():
        return []
    images = [
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(images, key=lambda item: str(item).lower())


def _image_files(directory: Path) -> list[Path]:
    """Lista imágenes de una carpeta de clase en orden alfabético."""
    if not directory.is_dir():
        return []
    files = [
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(files, key=lambda item: item.name.lower())


def _configured_class_dirs(
    root: Path,
    classes: list[str],
) -> list[tuple[str, Path]]:
    """Devuelve las carpetas de clase existentes, ignorando ``revisar``."""
    class_dirs: list[tuple[str, Path]] = []
    for name in classes:
        if name == REVIEW_LABEL:
            continue
        directory = root / name
        if directory.is_dir():
            class_dirs.append((name, directory))
    return class_dirs


def _shoulders_confident(
    confidences: np.ndarray,
    min_conf: float,
) -> bool:
    """Indica si ambos hombros superan la confianza mínima."""
    values = np.asarray(confidences, dtype=float).reshape(-1)
    if values.size <= max(SHOULDER_KEYPOINTS):
        return False
    shoulders = values[list(SHOULDER_KEYPOINTS)]
    return bool(
        np.all(np.isfinite(shoulders))
        and np.all(shoulders >= min_conf)
    )


def _keypoints_from_result(
    result: Any,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Extrae coordenadas y confianzas de keypoints de un resultado."""
    keypoints = getattr(result, "keypoints", None)
    if keypoints is None:
        return None, None

    points = _to_numpy(getattr(keypoints, "xy", None))
    confidences = _to_numpy(getattr(keypoints, "conf", None))
    if points is None or points.size == 0:
        return None, None
    if points.ndim != 3 or points.shape[2] < 2:
        return None, None

    points = points[:, :, :2]
    expected_shape = points.shape[:2]
    if confidences is None or confidences.shape != expected_shape:
        confidences = np.ones(expected_shape, dtype=np.float32)
    return points, confidences


def _draw_patch(
    image: np.ndarray,
    box: tuple[int, int, int, int],
    label: str,
) -> None:
    """Dibuja un parche y su etiqueta sobre la imagen de depuración."""
    x1, y1, x2, y2 = box
    color = DEBUG_COLORS.get(label, DEBUG_COLORS[REVIEW_LABEL])
    cv2.rectangle(image, (x1, y1), (x2, y2), color, DEBUG_THICKNESS)
    text_y = max(y1 - DEBUG_TEXT_OFFSET, 0)
    cv2.putText(
        image,
        label,
        (x1, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        DEBUG_FONT_SCALE,
        color,
        DEBUG_THICKNESS,
        cv2.LINE_AA,
    )


def _load_pose_model(weights: str) -> Any:
    """Carga el modelo de pose de Ultralytics una sola vez."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Falta la dependencia 'ultralytics'. "
            "Instala las dependencias de requirements.txt."
        ) from exc
    return YOLO(str(weights))


def _process_photo(
    model: Any,
    image_path: Path,
    cfg: dict[str, Any],
    crops_dir: Path,
    debug_dir: Path,
    stats: dict[str, Any],
    overwrite: bool,
) -> None:
    """Detecta personas en una foto, guarda parches y su depuración."""
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Aviso: no se pudo leer {image_path}")
        return

    detector_cfg = cfg["detector"]
    results = model.predict(
        source=image,
        imgsz=int(detector_cfg["imgsz"]),
        conf=float(detector_cfg["conf"]),
        verbose=False,
    )
    debug_image = image.copy()
    photo_name = image_path.stem

    if not results:
        _write_image(debug_dir / f"{photo_name}.jpg", debug_image, overwrite)
        return

    points, confidences = _keypoints_from_result(results[0])
    if points is None or confidences is None:
        _write_image(debug_dir / f"{photo_name}.jpg", debug_image, overwrite)
        return

    min_conf = float(detector_cfg["min_shoulder_conf"])
    out_size = int(cfg["patch"]["out_size"])

    for person_index in range(points.shape[0]):
        stats["people"] += 1
        person_conf = confidences[person_index]
        if not _shoulders_confident(person_conf, min_conf):
            stats["low_confidence"] += 1
            continue

        box = chest_patch_box(
            image.shape,
            points[person_index],
            person_conf,
            cfg,
        )
        if box is None:
            stats["size_discarded"] += 1
            continue

        x1, y1, x2, y2 = box
        crop = image[y1:y2, x1:x2]
        label = hsv_label(crop, cfg)
        stats["labels"][label] += 1
        patch = resize_patch(crop, out_size)
        destination = crops_dir / label / f"{photo_name}_{person_index}.jpg"
        if _write_image(destination, patch, overwrite):
            stats["written"] += 1
        _draw_patch(debug_image, box, label)

    _write_image(debug_dir / f"{photo_name}.jpg", debug_image, overwrite)


def _print_crops_summary(stats: dict[str, Any]) -> None:
    """Imprime el resumen de la etapa de recortes."""
    print("Resumen de recortes:")
    print(f"  fotos procesadas: {stats['photos']}")
    print(f"  personas detectadas: {stats['people']}")
    for label in (LABEL_HPC, LABEL_BIGDATA, REVIEW_LABEL):
        print(f"  recortes {label}: {stats['labels'][label]}")
    print(f"  recortes escritos: {stats['written']}")
    print(
        "  descartados por hombros poco confiables: "
        f"{stats['low_confidence']}"
    )
    print(f"  descartados por tamaño: {stats['size_discarded']}")


def run_crops(cfg: dict[str, Any], overwrite: bool = False) -> None:
    """Ejecuta la etapa ``crops`` sobre todas las fotos de entrada."""
    input_dir = Path(cfg["paths"]["input_dir"])
    output_dir = Path(cfg["paths"]["output_dir"])
    images = _input_images(input_dir)
    if not images:
        print(f"No se encontraron imágenes en {input_dir}")
        return

    model = _load_pose_model(cfg["detector"]["weights"])
    crops_dir = output_dir / "crops"
    debug_dir = output_dir / "debug"
    for label in (LABEL_HPC, LABEL_BIGDATA, REVIEW_LABEL):
        (crops_dir / label).mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    stats: dict[str, Any] = {
        "photos": 0,
        "people": 0,
        "labels": {
            LABEL_HPC: 0,
            LABEL_BIGDATA: 0,
            REVIEW_LABEL: 0,
        },
        "low_confidence": 0,
        "size_discarded": 0,
        "written": 0,
    }
    for image_path in images:
        _process_photo(
            model,
            image_path,
            cfg,
            crops_dir,
            debug_dir,
            stats,
            overwrite,
        )
        stats["photos"] += 1
    _print_crops_summary(stats)


def _collect_groups(
    class_dirs: list[tuple[str, Path]],
) -> dict[str, list[tuple[str, Path]]]:
    """Agrupa recortes por foto de origen conservando su clase."""
    groups: dict[str, list[tuple[str, Path]]] = {}
    for class_name, directory in class_dirs:
        for path in _image_files(directory):
            photo = group_of(path)
            groups.setdefault(photo, []).append((class_name, path))
    return groups


def _split_counts(total: int, ratios: dict[str, float]) -> dict[str, int]:
    """Reparte ``total`` elementos según proporciones usando restos."""
    names = list(ratios)
    if not names:
        raise ValueError("La configuración 'split' no define particiones")

    ratio_sum = sum(float(ratios[name]) for name in names)
    if not np.isclose(ratio_sum, 1.0):
        raise ValueError("Las proporciones de 'split' deben sumar 1")

    raw = {name: total * float(ratios[name]) for name in names}
    counts = {name: int(raw[name]) for name in names}
    remaining = total - sum(counts.values())
    order = sorted(
        names,
        key=lambda name: (-(raw[name] - counts[name]), names.index(name)),
    )
    for index in range(remaining):
        counts[order[index % len(order)]] += 1
    return counts


def _assign_photos(
    photos: list[str],
    counts: dict[str, int],
    seed: int,
) -> dict[str, str]:
    """Asigna fotos barajadas a particiones sin partir una misma foto."""
    shuffled = list(photos)
    random.Random(seed).shuffle(shuffled)
    assignment: dict[str, str] = {}
    start = 0
    for split_name, count in counts.items():
        for photo in shuffled[start:start + count]:
            assignment[photo] = split_name
        start += count
    return assignment


def split_items(
    items: list[str],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, str]:
    """Asigna elementos completos a train/val/test sin partirlos."""
    unique = sorted(set(items))
    if not unique:
        return {}
    counts = _split_counts(len(unique), ratios)
    return _assign_photos(unique, counts, seed)


def _print_split_summary(
    table: dict[str, dict[str, int]],
    class_names: list[str],
) -> None:
    """Imprime recortes por partición y avisa de clases vacías."""
    print("Recortes por partición y clase:")
    for split_name, class_counts in table.items():
        total = sum(class_counts.values())
        detail = ", ".join(
            f"{name}={class_counts[name]}" for name in class_names
        )
        print(f"  {split_name}: total={total} ({detail})")

    for split_name in ("val", "test"):
        if split_name not in table:
            continue
        for class_name in class_names:
            if table[split_name][class_name] == 0:
                print(
                    "Aviso: la clase "
                    f"'{class_name}' quedó vacía en {split_name}."
                )


def run_split(cfg: dict[str, Any], overwrite: bool = False) -> None:
    """Divide los recortes por foto de origen en train, val y test."""
    output_dir = Path(cfg["paths"]["output_dir"])
    crops_dir = output_dir / "crops"
    class_dirs = _configured_class_dirs(crops_dir, cfg["classes"])
    if not class_dirs:
        print(f"No se encontraron carpetas de clase en {crops_dir}")
        return

    groups = _collect_groups(class_dirs)
    photos = sorted(groups)
    split_names = list(cfg["split"])
    if len(photos) < len(split_names):
        print(
            "No se puede particionar por foto: se requieren al menos "
            f"{len(split_names)} fotos de origen y se encontraron "
            f"{len(photos)}. Agrega más fotos a {crops_dir}."
        )
        return

    counts = _split_counts(len(photos), cfg["split"])
    assignment = _assign_photos(photos, counts, int(cfg["seed"]))

    splits_dir = output_dir / "splits"
    class_names = [name for name, _ in class_dirs]
    table = {
        split_name: {name: 0 for name in class_names}
        for split_name in counts
    }
    for split_name in counts:
        for class_name in class_names:
            (splits_dir / split_name / class_name).mkdir(
                parents=True,
                exist_ok=True,
            )

    for photo, split_name in sorted(assignment.items()):
        for class_name, source in groups[photo]:
            destination = splits_dir / split_name / class_name / source.name
            _copy_file(source, destination, overwrite)
            table[split_name][class_name] += 1

    payload = {"seed": int(cfg["seed"]), "splits": assignment}
    _write_json(splits_dir / "splits.json", payload, overwrite)
    _print_split_summary(table, class_names)


def _rng_for_crop(
    filename: str,
    copy_index: int,
    seed: int,
) -> np.random.Generator:
    """Crea un generador reproducible para una copia de un recorte."""
    checksum = zlib.crc32(filename.encode("utf-8"))
    return np.random.default_rng([int(seed), int(checksum), int(copy_index)])


def rng_for_crop(
    filename: str,
    copy_index: int,
    seed: int,
) -> np.random.Generator:
    """Expone el generador reproducible usado por el aumento."""
    return _rng_for_crop(filename, copy_index, seed)


def run_augment(cfg: dict[str, Any], overwrite: bool = False) -> None:
    """Genera copias aumentadas solo a partir de ``splits/train``."""
    output_dir = Path(cfg["paths"]["output_dir"])
    splits_dir = output_dir / "splits"
    train_dir = splits_dir / "train"
    if not train_dir.is_dir():
        print(f"No existe la partición de entrenamiento: {train_dir}")
        return

    class_dirs = _configured_class_dirs(train_dir, cfg["classes"])
    if not class_dirs:
        print(f"No se encontraron carpetas de clase en {train_dir}")
        return

    copies = int(cfg["augment"]["copies_per_crop"])
    if copies < 1:
        print("Aviso: 'augment.copies_per_crop' debe ser al menos 1.")
        return

    augment_dir = splits_dir / "train_aug"
    seed = int(cfg["seed"])
    written = 0
    skipped = 0
    table: dict[str, int] = {}

    for class_name, directory in class_dirs:
        destination_dir = augment_dir / class_name
        destination_dir.mkdir(parents=True, exist_ok=True)
        table[class_name] = 0

        for crop_path in _image_files(directory):
            image = cv2.imread(str(crop_path))
            if image is None:
                print(f"Aviso: no se pudo leer {crop_path}")
                continue
            for copy_index in range(1, copies + 1):
                destination = (
                    destination_dir
                    / f"{crop_path.stem}_aug{copy_index}.jpg"
                )
                if destination.exists() and not overwrite:
                    skipped += 1
                    continue
                rng = _rng_for_crop(crop_path.name, copy_index, seed)
                augmented = augment(image, rng, cfg)
                if _write_image(destination, augmented, overwrite):
                    written += 1
                    table[class_name] += 1
                else:
                    skipped += 1

    print("Resumen de aumento:")
    print(f"  copias escritas: {written}")
    print(f"  copias ya existentes omitidas: {skipped}")
    for class_name, count in table.items():
        print(f"  {class_name}: {count}")


def build_parser() -> argparse.ArgumentParser:
    """Construye el parser de argumentos de la CLI."""
    parser = argparse.ArgumentParser(
        description="Extrae, divide y aumenta parches de pecho.",
    )
    parser.add_argument(
        "stage",
        choices=("crops", "split", "augment", "all"),
        help="Etapa a ejecutar.",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Ruta del archivo de configuración YAML.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Sobrescribe archivos de salida existentes.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Punto de entrada de la CLI."""
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)

    if args.stage in ("crops", "all"):
        run_crops(cfg, overwrite=args.overwrite)
    if args.stage in ("split", "all"):
        run_split(cfg, overwrite=args.overwrite)
    if args.stage in ("augment", "all"):
        run_augment(cfg, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
