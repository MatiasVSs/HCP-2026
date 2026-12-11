"""FastAPI backend for chest-patch classification and video buffering.

Exposes the following endpoints:
  POST /analyze-image  - classify a single uploaded image and return detections
  POST /analyze-video-buffer  - process a video buffer (3s) and return detections
  GET /health  - health check endpoint
"""

from __future__ import annotations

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

app = FastAPI(title="HCP-2026 Classification API", version="0.1.0")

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
    return {"status": "ok", "service": "HCP-2026 Classification API"}


def _get_cfg() -> dict[str, Any]:
    """Carga y cachea la configuración."""
    cfg = features.load_config("config.yaml")
    return cfg


def _get_model() -> Any:
    """Carga y cachea el modelo de pose de Ultralytics."""
    cfg = _get_cfg()
    model = features._load_pose_model(cfg["detector"]["weights"])
    return model


def _process_image_bytes(image_bytes: bytes) -> dict[str, Any]:
    """Procesa bytes de imagen y devuelve los resultados de clasificación."""
    cfg = _get_cfg()
    model = _get_model()

    # Decodificar imagen
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        return {"error": "No se pudo decodificar la imagen"}

    # Ejecutar detección de pose
    results = model.predict(
        source=image,
        imgsz=int(cfg["detector"]["imgsz"]),
        conf=float(cfg["detector"]["conf"]),
        verbose=False,
    )

    result = {
        "people": 0,
        "detections": [],
    }

    if not results:
        return result

    r = results[0]
    points, confidences = features._keypoints_from_result(r)
    if points is None or confidences is None:
        return result

    min_conf = float(cfg["detector"]["min_shoulder_conf"])
    min_px = float(cfg["detector"]["min_shoulder_px"])
    out_size = int(cfg["patch"]["out_size"])

    for person_index in range(points.shape[0]):
        person_conf = confidences[person_index]
        # Verificar confianza de hombros
        values = np.asarray(person_conf, dtype=float).reshape(-1)
        if values.size <= max(features.SHOULDER_KEYPOINTS):
            continue
        shoulders = values[list(features.SHOULDER_KEYPOINTS)]
        if not (np.all(np.isfinite(shoulders)) and np.all(shoulders >= min_conf)):
            continue
        shoulder_width = float(
            np.linalg.norm(points[person_index][1] - points[person_index][0])
        )
        if not np.isfinite(shoulder_width) or shoulder_width < min_px:
            continue

        # Calcular recorte de pecho
        patch_cfg = cfg["patch"]
        center_x = float(points[person_index][:, 0].mean())
        center_y = float(points[person_index][:, 1].mean())
        y_top = center_y + float(patch_cfg["y_offset_factor"]) * shoulder_width
        width = float(patch_cfg["width_factor"]) * shoulder_width
        height = float(patch_cfg["height_factor"]) * shoulder_width

        img_h, img_w = image.shape[:2]
        x1 = int(round(center_x - width / 2.0))
        x2 = int(round(center_x + width / 2.0))
        y1 = int(round(y_top))
        y2 = int(round(y_top + height))

        x1 = min(max(x1, 0), img_w)
        x2 = min(max(x2, 0), img_w)
        y1 = min(max(y1, 0), img_h)
        y2 = min(max(y2, 0), img_h)

        if x2 - x1 < min_px or y2 - y1 < min_px:
            continue

        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        label = features.hsv_label(crop, cfg)

        # Redimensionar parche
        patch = features.resize_patch(crop, out_size)

        result["people"] += 1
        result["detections"].append(
            {
                "index": person_index,
                "label": label,
                "shoulder_width_px": round(shoulder_width, 2),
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