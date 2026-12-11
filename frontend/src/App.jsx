import React, { useState, useRef, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import "./App.css";

function App() {
  const navigate = useNavigate();
  const [mode, setMode] = useState("image"); // "image" or "video"
  const [imageResult, setImageResult] = useState(null);
  const [videoResult, setVideoResult] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const videoRef = useRef(null);
  const [status, setStatus] = useState("listo"); // listo, procesando, error

  // --- Image classification ---
  const handleImageChange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    setStatus("procesando");
    setIsProcessing(true);
    setImageResult(null);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const resp = await fetch("/analyze-image", {
        method: "POST",
        body: formData,
      });

      if (!resp.ok) {
        const err = (await resp.json()) || { detail: "Error desconocido" };
        throw new Error(err.detail || "Error en la clasificación");
      }

      const result = await resp.json();
      setImageResult(result);
      setStatus("listo");
    } catch (err) {
      console.error(err);
      setStatus("error");
      alert("Error: " + err.message);
    } finally {
      setIsProcessing(false);
    }
  };

  // --- Video buffer (3 seconds) ---
  const handleStartVideo = async () => {
    if (!videoRef.current) return;

    setStatus("procesando");
    setIsProcessing(true);
    setVideoResult(null);

    try {
      const canvas = document.createElement("canvas");
      canvas.width = videoRef.current.videoWidth;
      canvas.height = videoRef.current.videoHeight;
      const ctx = canvas.getContext("2d");

      const duration = 3000; // 3 seconds
      const intervalId = setInterval(() => {
        ctx.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);
      }, 100); // ~10 FPS

      // After 3 seconds, capture the last frame and send it
      const timeoutId = setTimeout(async () => {
        clearInterval(intervalId);
        clearTimeout(timeoutId);

        // Capture last frame
        ctx.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);
        const dataURL = canvas.toDataURL("image/jpeg", 0.7);

        // Convert to blob and send as file
        const byteString = atob(dataURL.split(",")[1]);
        const ab = new ArrayBuffer(byteString.length);
        const ia = new Uint8Array(ab);
        for (let i = 0; i < byteString.length; i++) {
          ia[i] = byteString.charCodeAt(i);
        }
        const blob = new Blob([ia], { type: "image/jpeg" });
        const file = new File([blob], "webcam_frame3s.jpg", { type: "image/jpeg" });

        const formData = new FormData();
        formData.append("file", file);
        formData.append("duration_seconds", "3");

        const resp = await fetch("/analyze-video-buffer", {
          method: "POST",
          body: formData,
        });

        if (!resp.ok) {
          const err = (await resp.json()) || { detail: "Error desconocido" };
          throw new Error(err.detail || "Error en el análisis de video");
        }

        const result = await resp.json();
        setVideoResult(result);
        setStatus("listo");
        setIsProcessing(false);
      }, duration);

    } catch (err) {
      console.error(err);
      alert("Error: " + err.message);
      setIsProcessing(false);
    }
  };

  const handleClassifyLastFrame = async () => {
    if (!videoRef.current) return;

    setStatus("procesando");
    setIsProcessing(true);

    try {
      const canvas = document.createElement("canvas");
      canvas.width = videoRef.current.videoWidth;
      canvas.height = videoRef.current.videoHeight;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);

      const dataURL = canvas.toDataURL("image/jpeg", 0.7);
      const byteString = atob(dataURL.split(",")[1]);
      const ab = new ArrayBuffer(byteString.length);
      const ia = new Uint8Array(ab);
      for (let i = 0; i < byteString.length; i++) {
        ia[i] = byteString.charCodeAt(i);
      }
      const blob = new Blob([ia], { type: "image/jpeg" });
      const file = new File([blob], "webcam_frame.jpg", { type: "image/jpeg" });

      const formData = new FormData();
      formData.append("file", file);

      const resp = await fetch("/analyze-image", {
        method: "POST",
        body: formData,
      });

      if (!resp.ok) {
        const err = (await resp.json()) || { detail: "Error desconocido" };
        throw new Error(err.detail || "Error en la clasificación");
      }

      const result = await resp.json();
      setVideoResult(result);
      setStatus("listo");
    } catch (err) {
      console.error(err);
      setStatus("error");
      alert("Error: " + err.message);
    } finally {
      setIsProcessing(false);
    }
  };

  return (
    <div className="app-container">
      <header className="header">
        <h1>HCP-2026: Clasificación de Equipos</h1>
        <p>
          Clasifica personas por color de camisa (HPC: lila / Big Data: teal) usando
          YOLO pose + HSV heurística
        </p>
      </header>

      {/* Mode Switch */}
      <div style={{ marginBottom: "1.5rem", textAlign: "center" }}>
        <span className="status-dot" style={{ color: status === "procesando" ? "#f59e0b" : "#10b981" }} />
        <span>{status}</span>
        <button
          className={`btn ${mode === "image" ? "active" : ""}`}
          onClick={() => setMode("image")}
        >
          Subir imagen
        </button>
        <button
          className={`btn ${mode === "video" ? "active" : ""}`}
          onClick={() => setMode("video")}
        >
          Video en vivo (3s)
        </button>
      </div>

      {/* Image Classification Mode */}
      {mode === "image" && (
        <div className="card">
          <h2>Clasificar Imagen</h2>
          <label className="file-input" htmlFor="image-upload">
            <span>Seleccionar imagen</span>
          </label>
          <input
            type="file"
            id="image-upload"
            accept="image/*"
            onChange={handleImageChange}
            disabled={isProcessing}
          />

          {isProcessing && <p>Procesando...</p>}

          {imageResult && (
            <div className="results">
              <p>Personas detectadas: {imageResult.people}</p>
              {imageResult.detections.length > 0 && (
                <ul>
                  {imageResult.detections.map((det, i) => (
                    <li key={i} className="detected-person">
                      <strong>Persona {det.index + 1}:</strong> {det.label}
                      {det.shoulder_width_px !== undefined && (
                        <span> — ancho hombros: {det.shoulder_width_px} px</span>
                      )}
                    </li>
                  ))}
                </ul>
              )}
              {imageResult.people === 0 && <p>No se detectaron personas.</p>}
            </div>
          )}
        </div>
      )}

      {/* Video Mode */}
      {mode === "video" && (
        <div className="card">
          <h2>Video en Vivo (3 segundos)</h2>

          <div className="video-container">
            <video
              ref={videoRef}
              autoplay
              playsInline
              width="640"
              style={{ borderRadius: "4px" }}
            />
            <div className="overlay">
              <p className="status">Grabando 3 segundos...</p>
            </div>
          </div>

          <div className="controls">
            <button
              className="btn"
              onClick={handleStartVideo}
              disabled={isProcessing}
            >
              {isProcessing ? "Grabando..." : "Iniciar captura de 3s"}
            </button>
            <button
              className="btn"
              onClick={handleClassifyLastFrame}
              disabled={!videoRef.current || isProcessing}
            >
              Clasificar frame actual
            </button>
          </div>

          {videoResult && (
            <div style={{ marginTop: "1.5rem", paddingTop: "1.5rem", borderTop: "1px solid #eee" }}>
              <h3>Resultados:</h3>
              <p>Personas detectadas: {videoResult.people}</p>
              {videoResult.detections.length > 0 && (
                <ul>
                  {videoResult.detections.map((det, i) => (
                    <li key={i} className="detected-person">
                      <strong>Persona {det.index + 1}:</strong> {det.label}
                    </li>
                  ))}
                </ul>
              )}
              {videoResult.people === 0 && <p>No se detectaron personas.</p>}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default App;
