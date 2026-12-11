"""FastAPI backend for chest-patch classification and video buffering.

Exposes the following endpoints:
  POST /analyze-image  - classify a single uploaded image and return detections
  POST /analyze-video-buffer  - process a video buffer (3s) and return detections
  GET /health  - health check endpoint
"""

from __future__ import annotations

import functools
import io
import json
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import features  # the existing pipeline module

app = FastAPI(title="HPC-2026 Classification API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", include_in_schema=False)
async def health_check():
    """Health check endpoint for monitoring."""
    return {"status": "ok", "service": "HPC-2026 Classification API"}


BASE = Path(__file__).resolve().parent


@functools.lru_cache(maxsize=1)
def _get_cfg() -> dict[str, Any]:
    return features.load_config(BASE / "config.yaml")


@functools.lru_cache(maxsize=1)
def _get_model() -> Any:
    weights = BASE / _get_cfg()["detector"]["weights"]
    return features._load_pose_model(weights if weights.exists() else _get_cfg()["detector"]["weights"])


@functools.lru_cache(maxsize=1)
def _get_classifier() -> tuple[Any, dict[str, Any], list[str]]:
    """Carga la ANN entrenada (models/ann.pt) y su normalizador."""
    import torch

    import train

    models_dir = BASE / _get_cfg()["paths"]["models_dir"]
    payload = torch.load(models_dir / "ann.pt", map_location="cpu")
    classes = list(payload["classes"])
    net = train.build_ann_model(
        payload["input_dim"], payload["hidden_sizes"], payload["dropout"], len(classes)
    )
    net.load_state_dict(payload["state_dict"])
    net.eval()
    return net, features.load_standardizer(models_dir / payload["normalizer"]), classes


def _classify_patch(patch: np.ndarray) -> tuple[str, float]:
    import train

    net, normalizer, classes = _get_classifier()
    x = features.apply_standardizer(features.extract(patch)[None, :], normalizer)
    probs = train.predict_proba_ann(net, x)[0]
    idx = int(np.argmax(probs))
    return classes[idx], float(probs[idx])


def _process_image_bytes(image_bytes: bytes) -> dict[str, Any]:
    """Procesa bytes de imagen y devuelve los resultados de clasificación."""
    cfg = _get_cfg()
    model = _get_model()

    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return {"error": "No se pudo decodificar la imagen"}

    results = model.predict(
        source=image,
        imgsz=int(cfg["detector"]["imgsz"]),
        conf=float(cfg["detector"]["conf"]),
        verbose=False,
    )

    result: dict[str, Any] = {"people": 0, "detections": []}
    if not results:
        return result

    points, confidences = features._keypoints_from_result(results[0])
    if points is None or confidences is None:
        return result

    out_size = int(cfg["patch"]["out_size"])
    for person_index in range(points.shape[0]):
        box = features.chest_patch_box(
            image.shape, points[person_index], confidences[person_index], cfg
        )
        if box is None:
            continue
        x1, y1, x2, y2 = box
        patch = features.resize_patch(image[y1:y2, x1:x2], out_size)
        label, score = _classify_patch(patch)
        shoulders = points[person_index][list(features.SHOULDER_KEYPOINTS)]

        result["people"] += 1
        result["detections"].append(
            {
                "index": person_index,
                "label": label,
                "confidence": round(score, 4),
                "shoulder_width_px": round(float(np.linalg.norm(shoulders[1] - shoulders[0])), 2),
                "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                "patch_size": list(patch.shape[:2]),
            }
        )

    return result


@app.post("/analyze-image")
async def analyze_image(file: UploadFile = File(...)):
    """Clasifica una imagen única y devuelve las personas detectadas con sus etiquetas."""
    try:
        image_bytes = await file.read()
    except Exception as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})

    result = _process_image_bytes(image_bytes)
    if "error" in result:
        return JSONResponse(status_code=400, content=result)
    return JSONResponse(content=result)


@app.post("/analyze-video-buffer")
async def analyze_video_buffer(
    file: UploadFile = File(...),
    duration_seconds: int = 3,
):
    """Procesa un video de ``duration_seconds`` segundos y devuelve los buffers de personas detectadas.

    El cliente debe subir un video (o secuencia de frames). El servidor procesa los frames
    y devuelve una lista de detecciones con etiquetas y parches de pecho.
    """
    try:
        video_bytes = await file.read()
    except Exception as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})

    cfg = _get_cfg()
    model = _get_model()

    # Decodificar video desde bytes usando OpenCV
    import io
    video_buf = io.BytesIO(video_bytes)
    cap = cv2.VideoCapture()

    # Intentar abrir desde bytes pasando por archivo temporal
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
        tmp.write(video_bytes)
        tmp.flush()
        cap.open(tmp.name)

    if not cap.isOpened():
        return JSONResponse(
            status_code=400, content={"error": "No se pudo abrir el video"}
        )

    detections: list[dict[str, Any]] = []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Procesar cada frame
        result = _process_image_bytes(cv2.imencode(".jpg", frame)[1].tobytes())
        if result["people"] > 0:
            # Acumular detecciones (evitar duplicados muy cercanos)
            for det in result["detections"]:
                # Verificar si ya hay una detección muy similar
                is_dup = False
                for existing in detections:
                    if (
                        existing["label"] == det["label"]
                        and abs(existing["box"]["x1"] - det["box"]["x1"]) < 20
                        and abs(existing["box"]["y1"] - det["box"]["y1"]) < 20
                    ):
                        is_dup = True
                        break
                if not is_dup:
                    detections.append(det)

        frame_count += 1
        if frame_count >= 30:  # safety break para videos muy largos
            break

    cap.release()

    # Devolver solo los primeros 3 segundos worth de detecciones
    # (aproximadamente basándose en 30 FPS)
    max_dets = duration_seconds * 30  # ~30 FPS estimate
    return JSONResponse(
        content={"detections": detections[:max_dets], "duration_estimated": duration_seconds}
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)