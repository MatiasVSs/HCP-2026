import React, { useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import "./App.css";

const SAMPLE_IMAGES = [
  {
    id: "sample-1",
    src: "https://images.unsplash.com/photo-1521572163474-6864f9cf17ab?auto=format&fit=crop&w=900&q=80",
    name: "Ejemplo 1",
    label: "demo",
  },
  {
    id: "sample-2",
    src: "https://images.unsplash.com/photo-1523381210434-271e8be1f52b?auto=format&fit=crop&w=900&q=80",
    name: "Ejemplo 2",
    label: "demo",
  },
  {
    id: "sample-3",
    src: "https://images.unsplash.com/photo-1489987707025-afc232f7ea0f?auto=format&fit=crop&w=900&q=80",
    name: "Ejemplo 3",
    label: "demo",
  },
];

function labelTone(label) {
  if (!label) return "neutral";
  const v = label.toLowerCase();
  if (v.includes("hpc") || v.includes("lila")) return "hpc";
  if (v.includes("big") || v.includes("teal")) return "bigdata";
  if (v.includes("review")) return "review";
  return "neutral";
}

function App() {
  const [mode, setMode] = useState("image");
  const [items, setItems] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [status, setStatus] = useState("Listo para analizar");
  const [videoResult, setVideoResult] = useState(null);
  const [error, setError] = useState("");
  const videoRef = useRef(null);
  const fileInputRef = useRef(null);
  const streamRef = useRef(null);

  useEffect(() => {
    async function startCamera() {
      try {
        if (mode !== "video") return;
        if (streamRef.current) return;
        const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      } catch (err) {
        console.error(err);
        setError("No se pudo acceder a la cámara. Revisa permisos del navegador.");
      }
    }
    function stopCamera() {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
      if (videoRef.current) videoRef.current.srcObject = null;
    }

    if (mode === "video") startCamera();
    else stopCamera();

    return () => {
      // stop only when unmounting; mode switches handled above
    };
  }, [mode]);

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
    };
  }, []);

  const carouselItems = useMemo(() => {
    const base = items.length > 0 ? items : SAMPLE_IMAGES;
    // Duplicate for seamless loop
    return [...base, ...base].map((item, index) => ({ ...item, _key: `${item.id}-${index}` }));
  }, [items]);

  const selectedItem = items.find((i) => i.id === selectedId) || items[items.length - 1] || null;

  const handlePickImages = () => {
    fileInputRef.current?.click();
  };

  const analyzeFile = async (file) => {
    const formData = new FormData();
    formData.append("file", file);
    const resp = await fetch("/analyze-image", {
      method: "POST",
      body: formData,
    });
    if (!resp.ok) {
      let detail = "Error en la clasificación";
      try {
        const err = await resp.json();
        detail = err.detail || err.error || detail;
      } catch {
        // ignore
      }
      throw new Error(detail);
    }
    return resp.json();
  };

  const handleImageChange = async (e) => {
    const files = Array.from(e.target.files || []);
    if (!files.length) return;

    setError("");
    setIsProcessing(true);
    setStatus(`Analizando ${files.length} imagen${files.length > 1 ? "es" : ""}...`);

    for (const file of files) {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
      const src = URL.createObjectURL(file);
      const placeholder = {
        id,
        src,
        name: file.name,
        result: null,
        loading: true,
      };
      setItems((prev) => [...prev, placeholder]);
      setSelectedId(id);

      try {
        const result = await analyzeFile(file);
        setItems((prev) =>
          prev.map((it) => (it.id === id ? { ...it, result, loading: false } : it))
        );
      } catch (err) {
        console.error(err);
        setItems((prev) =>
          prev.map((it) =>
            it.id === id ? { ...it, loading: false, error: err.message || "Error" } : it
          )
        );
        setError(err.message || "Error al analizar la imagen");
      }
    }

    setIsProcessing(false);
    setStatus("Listo para analizar");
    // reset input so same file can be selected again
    e.target.value = "";
  };

  const handleStartVideo = async () => {
    if (!videoRef.current) return;
    setError("");
    setStatus("Capturando video (3s)...");
    setIsProcessing(true);
    setVideoResult(null);

    try {
      const canvas = document.createElement("canvas");
      canvas.width = videoRef.current.videoWidth || 640;
      canvas.height = videoRef.current.videoHeight || 480;
      const ctx = canvas.getContext("2d");
      const duration = 3000;
      const intervalId = setInterval(() => {
        if (videoRef.current) ctx.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);
      }, 100);

      setTimeout(async () => {
        clearInterval(intervalId);
        try {
          ctx.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);
          const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.85));
          const file = new File([blob], "webcam_frame3s.jpg", { type: "image/jpeg" });
          const formData = new FormData();
          formData.append("file", file);
          formData.append("duration_seconds", "3");

          const resp = await fetch("/analyze-video-buffer", { method: "POST", body: formData });
          if (!resp.ok) {
            let detail = "Error en el análisis de video";
            try {
              const err = await resp.json();
              detail = err.detail || err.error || detail;
            } catch {}
            throw new Error(detail);
          }
          const result = await resp.json();
          setVideoResult(result);
          setStatus("Listo para analizar");
        } catch (err) {
          console.error(err);
          setError(err.message || "Error al analizar video");
          setStatus("Error");
        } finally {
          setIsProcessing(false);
        }
      }, duration);
    } catch (err) {
      console.error(err);
      setError(err.message || "Error al iniciar captura");
      setStatus("Error");
      setIsProcessing(false);
    }
  };

  const handleClassifyLastFrame = async () => {
    if (!videoRef.current) return;
    setError("");
    setStatus("Analizando frame...");
    setIsProcessing(true);
    try {
      const canvas = document.createElement("canvas");
      canvas.width = videoRef.current.videoWidth || 640;
      canvas.height = videoRef.current.videoHeight || 480;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.85));
      const file = new File([blob], "webcam_frame.jpg", { type: "image/jpeg" });
      const result = await analyzeFile(file);
      setVideoResult(result);
      setStatus("Listo para analizar");
    } catch (err) {
      console.error(err);
      setError(err.message || "Error al analizar frame");
      setStatus("Error");
    } finally {
      setIsProcessing(false);
    }
  };

  return (
    <div className="app">
      <div className="ambient ambient-a" />
      <div className="ambient ambient-b" />

      <header className="hero">
        <motion.p
          className="eyebrow"
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5 }}
        >
          HCP 2026 • Visión por computadora
        </motion.p>
        <motion.h1
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.05 }}
        >
          Clasificación de equipos
          <span className="hero-accent"> en movimiento.</span>
        </motion.h1>
        <motion.p
          className="hero-sub"
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.1 }}
        >
          Sube imágenes y observa cómo se integran al carrusel. Detectamos personas y
          clasificamos por color de camiseta (HPC / Big Data).
        </motion.p>

        <motion.div
          className="hero-actions"
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.15 }}
        >
          <motion.button
            className={`pill-btn ${mode === "image" ? "active" : ""}`}
            onClick={() => setMode("image")}
            whileHover={{ y: -2, scale: 1.01 }}
            whileTap={{ scale: 0.98 }}
          >
            <span className="btn-dot" />
            Imágenes
          </motion.button>
          <motion.button
            className={`pill-btn ${mode === "video" ? "active" : ""}`}
            onClick={() => setMode("video")}
            whileHover={{ y: -2, scale: 1.01 }}
            whileTap={{ scale: 0.98 }}
          >
            <span className="btn-dot" />
            Video en vivo
          </motion.button>
          <motion.button
            className="pill-btn primary"
            onClick={handlePickImages}
            whileHover={{ y: -2, scale: 1.01 }}
            whileTap={{ scale: 0.98 }}
          >
            + Agregar imágenes
          </motion.button>
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            multiple
            onChange={handleImageChange}
            className="hidden-input"
          />
        </motion.div>

        <div className="status-row">
          <span className={`status-pill ${isProcessing ? "busy" : error ? "error" : "ok"}`}>
            <span className="pulse" />
            {status}
          </span>
          <span className="status-meta">{items.length} imagen{items.length === 1 ? "" : "es"} en la galería</span>
        </div>
        {error && <p className="error-banner">{error}</p>}
      </header>

      <section className="carousel-section">
        <div className="section-head">
          <div>
            <p className="section-kicker">Galería en movimiento</p>
            <h2>Las imágenes se suman al carrusel</h2>
          </div>
          <p className="section-note">
            {items.length === 0 ? "Mostrando ejemplos. Sube tus fotos para verlas girar aquí." : "Auto-scroll infinito • se actualiza al agregar imágenes"}
          </p>
        </div>

        <div className="carousel-viewport">
          <div className="carousel-fade left" />
          <div className="carousel-fade right" />
          <motion.div
            className="carousel-track"
            animate={{ x: ["0%", "-50%"] }}
            transition={{ duration: Math.max(18, carouselItems.length * 2.2), ease: "linear", repeat: Infinity }}
          >
            {carouselItems.map((item) => {
              const tone = labelTone(item.result?.detections?.[0]?.label || item.label);
              const isSelected = selectedItem?.id === item.id;
              return (
                <motion.button
                  key={item._key}
                  className={`carousel-card ${isSelected ? "selected" : ""}`}
                  onClick={() => !item.id.startsWith("sample-") && setSelectedId(item.id)}
                  whileHover={{ y: -6, rotate: -0.4 }}
                  transition={{ type: "spring", stiffness: 260, damping: 20 }}
                >
                  <div className="card-image-wrap">
                    <img src={item.src} alt={item.name} className="card-image" />
                    <div className="card-overlay" />
                    <div className="card-topline">
                      <span className={`badge ${tone}`}>
                        {item.loading ? "Analizando..." : item.result?.detections?.[0]?.label || item.label || "Sin analizar"}
                      </span>
                      {item.result && <span className="mini-count">{item.result.people} pers.</span>}
                    </div>
                  </div>
                  <div className="card-meta">
                    <span className="card-name">{item.name}</span>
                    <span className="card-sub">
                      {item.error ? "Error" : item.result ? `${item.result.people} detección(es)` : item.loading ? "Procesando" : "Lista"}
                    </span>
                  </div>
                </motion.button>
              );
            })}
          </motion.div>
        </div>
      </section>

      <main className="workspace">
        <AnimatePresence mode="wait">
          {mode === "image" ? (
            <motion.section
              key="image-mode"
              className="panel"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              transition={{ duration: 0.35 }}
            >
              <div className="panel-header">
                <div>
                  <p className="section-kicker">Modo imagen</p>
                  <h2>Analiza y acumula imágenes</h2>
                </div>
                <motion.button className="pill-btn primary small" onClick={handlePickImages} whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.98 }}>
                  Seleccionar archivos
                </motion.button>
              </div>

              <div className="detail-grid">
                <div className="detail-media">
                  {selectedItem ? (
                    <img src={selectedItem.src} alt={selectedItem.name} />
                  ) : (
                    <div className="empty-media">
                      <p>Agrega imágenes para ver el análisis aquí.</p>
                      <button className="text-btn" onClick={handlePickImages}>Subir imagen</button>
                    </div>
                  )}
                </div>
                <div className="detail-info">
                  <p className="section-kicker">Resultado</p>
                  <h3>{selectedItem ? selectedItem.name : "Sin selección"}</h3>
                  {!selectedItem && <p className="muted">Las detecciones aparecerán aquí.</p>}
                  {selectedItem?.loading && <p className="muted">Analizando imagen con el modelo...</p>}
                  {selectedItem?.error && <p className="error-banner inline">{selectedItem.error}</p>}
                  {selectedItem?.result && (
                    <div className="result-block">
                      <div className="result-summary">
                        <span className="big-number">{selectedItem.result.people}</span>
                        <span className="muted">persona(s) detectada(s)</span>
                      </div>
                      <div className="detections-list">
                        {selectedItem.result.detections?.length ? (
                          selectedItem.result.detections.map((det, i) => (
                            <div key={i} className="detection-row">
                              <span className={`badge ${labelTone(det.label)}`}>{det.label}</span>
                              <span className="det-name">Persona {det.index + 1}</span>
                              {det.shoulder_width_px && <span className="muted">{det.shoulder_width_px}px hombros</span>}
                            </div>
                          ))
                        ) : (
                          <p className="muted">No se detectaron personas.</p>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </motion.section>
          ) : (
            <motion.section
              key="video-mode"
              className="panel"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              transition={{ duration: 0.35 }}
            >
              <div className="panel-header">
                <div>
                  <p className="section-kicker">Modo video</p>
                  <h2>Captura en vivo y clasifica</h2>
                </div>
              </div>
              <div className="video-layout">
                <div className="video-frame">
                  <video
                    ref={(el) => {
                      videoRef.current = el;
                      if (el && streamRef.current) el.srcObject = streamRef.current;
                    }}
                    autoPlay
                    playsInline
                    muted
                    className="video-el"
                  />
                  <div className="video-overlay">
                    <span className={`status-pill ${isProcessing ? "busy" : "ok"}`}>
                      <span className="pulse" />
                      {isProcessing ? "Procesando..." : "Cámara lista"}
                    </span>
                  </div>
                </div>
                <div className="video-actions">
                  <p className="muted">Captura un buffer de 3 segundos o analiza el frame actual.</p>
                  <div className="hero-actions left">
                    <motion.button className="pill-btn primary" onClick={handleStartVideo} disabled={isProcessing} whileHover={{ y: -2 }} whileTap={{ scale: 0.98 }}>
                      Iniciar captura de 3s
                    </motion.button>
                    <motion.button className="pill-btn" onClick={handleClassifyLastFrame} disabled={isProcessing} whileHover={{ y: -2 }} whileTap={{ scale: 0.98 }}>
                      Clasificar frame actual
                    </motion.button>
                  </div>
                  <div className="result-block compact">
                    <p className="section-kicker">Resultado de video</p>
                    {videoResult ? (
                      <>
                        <div className="result-summary">
                          <span className="big-number">{videoResult.people ?? videoResult.detections?.length ?? 0}</span>
                          <span className="muted">persona(s) detectada(s)</span>
                        </div>
                        <div className="detections-list">
                          {(videoResult.detections || []).length ? (
                            videoResult.detections.map((det, i) => (
                              <div key={i} className="detection-row">
                                <span className={`badge ${labelTone(det.label)}`}>{det.label}</span>
                                <span className="det-name">Persona {det.index != null ? det.index + 1 : i + 1}</span>
                              </div>
                            ))
                          ) : (
                            <p className="muted">No se detectaron personas.</p>
                          )}
                        </div>
                      </>
                    ) : (
                      <p className="muted">Aún no hay resultados de video.</p>
                    )}
                  </div>
                </div>
              </div>
            </motion.section>
          )}
        </AnimatePresence>
      </main>

      <footer className="footer">
        <span>HCP-2026</span>
        <span className="muted">YOLO pose + HSV • FastAPI + React + Motion</span>
      </footer>
    </div>
  );
}

export default App;
