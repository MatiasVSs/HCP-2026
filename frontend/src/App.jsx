import React, { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import LineWaves from "./components/LineWaves";
import PathLoader from "./components/PathLoader";
import CircularCarousel from "./components/CircularCarousel";
import ParticleRevealImage from "./components/ParticleRevealImage";
import "./App.css";

const TRAINING_SAMPLES = [
  { id: "train-1", src: "https://images.unsplash.com/photo-1521572163474-6864f9cf17ab?auto=format&fit=crop&w=900&q=80", name: "Muestra 01", label: "hpc" },
  { id: "train-2", src: "https://images.unsplash.com/photo-1523381210434-271e8be1f52b?auto=format&fit=crop&w=900&q=80", name: "Muestra 02", label: "bigdata" },
  { id: "train-3", src: "https://images.unsplash.com/photo-1489987707025-afc232f7ea0f?auto=format&fit=crop&w=900&q=80", name: "Muestra 03", label: "hpc" },
  { id: "train-4", src: "https://images.unsplash.com/photo-1562157873-818bc0726f68?auto=format&fit=crop&w=900&q=80", name: "Muestra 04", label: "bigdata" },
  { id: "train-5", src: "https://images.unsplash.com/photo-1618354691373-d851c5c3a990?auto=format&fit=crop&w=900&q=80", name: "Muestra 05", label: "hpc" },
  { id: "train-6", src: "https://images.unsplash.com/photo-1576566588028-4147f3842f27?auto=format&fit=crop&w=900&q=80", name: "Muestra 06", label: "bigdata" },
];

function toneFor(label) {
  const v = (label || "").toLowerCase();
  if (v.includes("hpc") || v.includes("lila") || v.includes("morado")) return "hpc";
  if (v.includes("big") || v.includes("teal") || v.includes("verde")) return "bigdata";
  if (v.includes("revis") || v.includes("review") || v.includes("unknown")) return "review";
  return "neutral";
}

function summaryFor(result) {
  if (!result) return "Aún no hay clasificación para esta imagen.";
  const n = result.people ?? result.detections?.length ?? 0;
  if (n === 0) return "No se detectaron personas en la imagen. Prueba con otra foto donde el torso sea visible.";
  const labels = (result.detections || []).map((d) => d.label);
  const hpc = labels.filter((l) => toneFor(l) === "hpc").length;
  const big = labels.filter((l) => toneFor(l) === "bigdata").length;
  const other = labels.length - hpc - big;
  const parts = [];
  if (hpc) parts.push(`${hpc} HPC`);
  if (big) parts.push(`${big} Big Data`);
  if (other) parts.push(`${other} en revisión`);
  return `Se detectó ${n} persona${n === 1 ? "" : "s"}. Clasificación: ${parts.join(", ") || "sin etiqueta"}.`;
}

export default function App() {
  const [screen, setScreen] = useState("intro"); // intro | home | live | file | training
  const [items, setItems] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [status, setStatus] = useState("Listo");
  const [error, setError] = useState("");
  const [videoResult, setVideoResult] = useState(null);
  const [cameraReady, setCameraReady] = useState(false);
  const [liveOn, setLiveOn] = useState(true);
  const [liveBoxes, setLiveBoxes] = useState({ w: 640, h: 480, dets: [] });
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const fileInputRef = useRef(null);

  const selectedItem = items.find((i) => i.id === selectedId) || null;

  // camera management
  useEffect(() => {
    async function start() {
      if (screen !== "live") return;
      try {
        if (streamRef.current) return;
        const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
        streamRef.current = stream;
        setCameraReady(true);
        if (videoRef.current) videoRef.current.srcObject = stream;
      } catch (err) {
        console.error(err);
        setError("No se pudo acceder a la cámara. Revisa permisos del navegador.");
      }
    }
    function stop() {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
      setCameraReady(false);
      if (videoRef.current) videoRef.current.srcObject = null;
    }
    if (screen === "live") start();
    else stop();
    return () => {};
  }, [screen]);

  useEffect(() => () => {
    if (streamRef.current) streamRef.current.getTracks().forEach((t) => t.stop());
  }, []);

  const removeItem = (item) => {
    URL.revokeObjectURL(item.src);
    setItems((prev) => prev.filter((it) => it.id !== item.id));
    setSelectedId((id) => (id === item.id ? null : id));
  };

  const analyzeFile = async (file, endpoint = "/analyze-image") => {
    const formData = new FormData();
    formData.append("file", file);
    const t0 = performance.now();
    const resp = await fetch(endpoint, { method: "POST", body: formData });
    if (!resp.ok) {
      let detail = "Error en la clasificación";
      try { const err = await resp.json(); detail = err.detail || err.error || detail; } catch {}
      throw new Error(detail);
    }
    const data = await resp.json();
    data.client_ms = Math.round(performance.now() - t0);
    return data;
  };

  const handleFiles = async (e) => {
    const files = Array.from(e.target.files || []);
    if (!files.length) return;
    setError("");
    for (const file of files) {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
      const src = URL.createObjectURL(file);
      const placeholder = { id, src, name: file.name, result: null, loading: true, error: null };
      setItems((prev) => [...prev, placeholder]);
      setSelectedId(id);
      setIsProcessing(true);
      setStatus("Analizando imagen...");
      try {
        const result = await analyzeFile(file);
        setItems((prev) => prev.map((it) => (it.id === id ? { ...it, result, loading: false } : it)));
      } catch (err) {
        console.error(err);
        setError(err.message || "Error al analizar imagen");
        setItems((prev) => prev.map((it) => (it.id === id ? { ...it, loading: false, error: err.message } : it)));
      } finally {
        setIsProcessing(false);
        setStatus("Listo");
      }
    }
    e.target.value = "";
  };

  const captureFrameBlob = async () => {
    const video = videoRef.current;
    const canvas = document.createElement("canvas");
    canvas.width = video?.videoWidth || 640;
    canvas.height = video?.videoHeight || 480;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    return await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
  };

  const handleLiveCapture = async () => {
    if (!videoRef.current) return;
    setError("");
    setIsProcessing(true);
    setStatus("Analizando frame en vivo...");
    try {
      const blob = await captureFrameBlob();
      const file = new File([blob], `live-${Date.now()}.jpg`, { type: "image/jpeg" });
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
      const src = URL.createObjectURL(file);
      setItems((prev) => [...prev, { id, src, name: "Captura en vivo", result: null, loading: true, error: null }]);
      setSelectedId(id);
      const result = await analyzeFile(file);
      setItems((prev) => prev.map((it) => (it.id === id ? { ...it, result, loading: false } : it)));
      setVideoResult(result);
    } catch (err) {
      console.error(err);
      setError(err.message || "Error al analizar frame");
    } finally {
      setIsProcessing(false);
      setStatus("Listo");
    }
  };

  // Continuous recognition: one request in flight at a time, next frame sent when the last returns.
  useEffect(() => {
    if (screen !== "live" || !cameraReady || !liveOn) return;
    let cancelled = false;
    (async () => {
      while (!cancelled) {
        const video = videoRef.current;
        if (!video?.videoWidth) { await new Promise((r) => setTimeout(r, 200)); continue; }
        try {
          const scale = Math.min(1, 640 / video.videoWidth);
          const canvas = document.createElement("canvas");
          canvas.width = Math.round(video.videoWidth * scale);
          canvas.height = Math.round(video.videoHeight * scale);
          canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
          const blob = await new Promise((r) => canvas.toBlob(r, "image/jpeg", 0.7));
          const result = await analyzeFile(new File([blob], "frame.jpg", { type: "image/jpeg" }));
          if (cancelled) break;
          setLiveBoxes({ w: canvas.width, h: canvas.height, dets: result.detections || [] });
          setVideoResult(result);
          setError("");
        } catch (err) {
          if (cancelled) break;
          console.error(err);
          setError(err.message || "Error en el reconocimiento en vivo");
          await new Promise((r) => setTimeout(r, 1000));
        }
      }
    })();
    return () => { cancelled = true; setLiveBoxes((b) => ({ ...b, dets: [] })); };
  }, [screen, cameraReady, liveOn]);

  const goIntro = () => { setError(""); setScreen("intro"); };
  const goStart = () => { setError(""); setScreen("home"); };
  const nav = (s) => { setError(""); setScreen(s); };

  return (
    <div className="app">
      <AnimatePresence mode="wait">
        {screen === "intro" ? (
          <motion.section
            key="intro"
            className="screen intro-screen"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0, scale: 1.02 }}
            transition={{ duration: 0.6 }}
          >
            <div className="intro-bg">
              <LineWaves
                color1="#f5efff"
                color2="#c084fc"
                color3="#ffffff"
                speed={0.28}
                lineCount={72}
                lineWidth={1.2}
                highlight={1}
                warpIntensity={1}
                rotation={0}
                enableMouseInteraction
                colorCycleSpeed={0.8}
                glow={0.7}
                brightness={1}
                highlightWidth={1}
                warpScale={1}
                edgeFade={0.15}
                mouseInfluence={1.8}
                clickRipple
                intro
                lightMode={false}
                opacity={1}
              />
            </div>
            <div className="intro-overlay" />
            <div className="intro-content">
              <motion.p className="intro-kicker" initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.2, duration: 0.7 }}>
                HPC 2026 • Visión por computadora
              </motion.p>
              <motion.h1 className="brand-title" initial={{ opacity: 0, y: 24 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.35, duration: 0.8 }}>
                <BrandName />
              </motion.h1>
              <motion.p className="intro-tag" initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.55, duration: 0.7 }}>
                Detecta. Clasifica. Descubre el equipo.
              </motion.p>
              <motion.button
                className="start-btn"
                onClick={goStart}
                initial={{ opacity: 0, y: 16 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: 0.75, duration: 0.7 }}
                whileHover={{ scale: 1.03, y: -2 }}
                whileTap={{ scale: 0.98 }}
              >
                <span className="start-btn-glow" />
                <span className="start-btn-label">Empezar</span>
                <span className="start-btn-arrow">→</span>
              </motion.button>
            </div>
          </motion.section>
        ) : (
          <motion.section
            key="app"
            className="screen app-screen"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.5 }}
          >
            <header className="topbar">
              <button className="brand-mark" onClick={goIntro}>
                <BrandName />
              </button>
              <nav className="topnav">
                <button className={`nav-link ${screen === "home" ? "active" : ""}`} onClick={() => nav("home")}>Inicio</button>
                <button className={`nav-link ${screen === "file" ? "active" : ""}`} onClick={() => nav("file")}>Imagen</button>
                <button className={`nav-link ${screen === "live" ? "active" : ""}`} onClick={() => nav("live")}>En vivo</button>
                <button className={`nav-link ${screen === "training" ? "active" : ""}`} onClick={() => nav("training")}>Entrenamiento</button>
              </nav>
            </header>

            <AnimatePresence mode="wait">
              {screen === "home" && (
                <motion.div key="home" className="page home-page" initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }} transition={{ duration: 0.45 }}>
                  <div className="home-hero home-hero-centered">
                    <p className="eyebrow">Clasificación inteligente</p>
                    <h2 className="home-title">
                      Ve la camiseta.
                      <br />
                      <span className="soft">Conoce al equipo.</span>
                    </h2>
                    <p className="home-sub home-sub-centered">
                      Sube una foto o usa la cámara en vivo. Nuestro modelo detecta personas y
                      clasifica su equipo por el color de la camiseta.
                    </p>
                    <div className="choice-actions">
                      <motion.button className="action-btn action-btn-primary" onClick={() => nav("live")} whileHover={{ y: -3, scale: 1.01 }} whileTap={{ scale: 0.98 }}>
                        <span className="action-btn-icon" aria-hidden="true">
                          <svg width="20" height="20" viewBox="0 0 24 24" fill="none"><path d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"/></svg>
                        </span>
                        <span className="action-btn-text">
                          <span className="action-btn-label">Identificar en vivo</span>
                          <span className="action-btn-meta">Usar cámara</span>
                        </span>
                      </motion.button>

                      <motion.button className="action-btn action-btn-secondary" onClick={() => nav("file")} whileHover={{ y: -3, scale: 1.01 }} whileTap={{ scale: 0.98 }}>
                        <span className="action-btn-icon" aria-hidden="true">
                          <svg width="20" height="20" viewBox="0 0 24 24" fill="none"><path d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"/></svg>
                        </span>
                        <span className="action-btn-text">
                          <span className="action-btn-label">Identificar archivo</span>
                          <span className="action-btn-meta">Subir imagen</span>
                        </span>
                      </motion.button>
                    </div>
                  </div>
                </motion.div>
              )}

              {screen === "file" && (
                <motion.div key="file" className="page" initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }} transition={{ duration: 0.45 }}>
                  <div className="page-head">
                    <div>
                      <p className="eyebrow">Modo archivo</p>
                      <h2 className="page-title">Identificar por imagen</h2>
                      <p className="home-sub">Sube una o varias imágenes. Se agregarán a la galería y se clasificarán automáticamente.</p>
                    </div>
                    <motion.button className="primary-btn" onClick={() => fileInputRef.current?.click()} whileHover={{ y: -2, scale: 1.01 }} whileTap={{ scale: 0.98 }}>
                      + Agregar imágenes
                    </motion.button>
                    <input ref={fileInputRef} type="file" accept="image/*" multiple onChange={handleFiles} className="hidden-input" />
                  </div>

                  {isProcessing && (
                    <div className="loading-wrap">
                      <PathLoader label={status} />
                    </div>
                  )}
                  {error && <p className="error-banner">{error}</p>}

                  <div className="gallery-block">
                    <div className="section-head">
                      <div>
                        <p className="eyebrow">Galería</p>
                        <h3 className="section-title">{items.length < 4 ? "Tus imágenes" : "Carrusel de imágenes"}</h3>
                      </div>
                      <p className="section-note">
                        {items.length === 0
                          ? "Aún no hay imágenes."
                          : items.length < 4
                          ? `${items.length} ${items.length === 1 ? "imagen" : "imágenes"}. Al llegar a 4 se activa el carrusel.`
                          : `${items.length} imágenes • carrusel activo`}
                      </p>
                    </div>
                    <CircularCarousel items={items} onSelect={(it) => setSelectedId(it.id)} onRemove={removeItem} selectedId={selectedId} />
                  </div>

                  <AnimatePresence>
                    {selectedItem && (
                      <motion.div initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 10 }}>
                        <ResultCard item={selectedItem} />
                      </motion.div>
                    )}
                  </AnimatePresence>
                </motion.div>
              )}

              {screen === "live" && (
                <motion.div key="live" className="page" initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }} transition={{ duration: 0.45 }}>
                  <div className="page-head">
                    <div>
                      <p className="eyebrow">Modo en vivo</p>
                      <h2 className="page-title">Identificar en cámara</h2>
                      <p className="home-sub">El reconocimiento corre en vivo sobre la cámara. Usa la captura para guardar un frame en la galería.</p>
                    </div>
                  </div>

                  {error && <p className="error-banner">{error}</p>}

                  <div className="live-layout">
                    <div className="video-shell">
                      <video
                        ref={(el) => { videoRef.current = el; if (el && streamRef.current) el.srcObject = streamRef.current; }}
                        autoPlay
                        playsInline
                        muted
                        className="video-el"
                      />
                      <svg
                        className="video-overlay"
                        viewBox={`0 0 ${liveBoxes.w} ${liveBoxes.h}`}
                        preserveAspectRatio="xMidYMid slice"
                      >
                        {liveBoxes.dets.map((d, i) => (
                          <g key={i} className={`det-box ${toneFor(d.label)}`}>
                            <rect x={d.box.x1} y={d.box.y1} width={d.box.x2 - d.box.x1} height={d.box.y2 - d.box.y1} />
                            <text x={d.box.x1} y={Math.max(14, d.box.y1 - 6)}>{d.label}</text>
                          </g>
                        ))}
                      </svg>
                      <div className="video-badge">
                        <span className={`dot ${cameraReady ? "on" : ""}`} />
                        {cameraReady ? "Cámara activa" : "Iniciando cámara..."}
                      </div>
                      {isProcessing && (
                        <div className="video-loading">
                          <PathLoader label="Analizando frame..." />
                        </div>
                      )}
                    </div>

                    <div className="live-panel">
                      <p className="eyebrow">Control</p>
                      <h3 className="section-title">Captura y análisis</h3>
                      <p className="muted">Las detecciones se dibujan sobre el video en tiempo real.</p>
                      <div className="live-action">
                        <motion.button className="ghost-btn" onClick={() => setLiveOn((v) => !v)} whileTap={{ scale: 0.98 }}>
                          {liveOn ? "Pausar reconocimiento" : "Reanudar reconocimiento"}
                        </motion.button>
                      </div>
                      <div className="live-alt">
                        <motion.button className="ghost-btn" onClick={handleLiveCapture} disabled={!cameraReady || isProcessing} whileTap={{ scale: 0.98 }}>
                          Capturar a la galería
                        </motion.button>
                      </div>

                      <div className="live-result">
                        <p className="eyebrow">Último resultado</p>
                        {videoResult ? (
                          <>
                            <div className="result-summary">
                              <span className="big-number">{videoResult.people ?? videoResult.detections?.length ?? 0}</span>
                              <span className="muted">{(videoResult.people ?? videoResult.detections?.length ?? 0) === 1 ? "persona" : "personas"}</span>
                            </div>
                            <p className="muted">{summaryFor(videoResult)}</p>
                            <ModelsPanel result={videoResult} />
                          </>
                        ) : (
                          <p className="muted">Aún no hay capturas analizadas.</p>
                        )}
                      </div>
                    </div>
                  </div>

                  {items.length > 0 && (
                    <div className="gallery-block">
                      <div className="section-head">
                        <div>
                          <p className="eyebrow">Capturas acumuladas</p>
                          <h3 className="section-title">Galería de sesión</h3>
                        </div>
                      </div>
                      <CircularCarousel items={items} onSelect={(it) => setSelectedId(it.id)} onRemove={removeItem} selectedId={selectedId} />
                      {selectedItem && <ResultCard item={selectedItem} />}
                    </div>
                  )}
                </motion.div>
              )}

              {screen === "training" && (
                <motion.div key="training" className="page" initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }} transition={{ duration: 0.45 }}>
                  <div className="page-head">
                    <div>
                      <p className="eyebrow">Dataset</p>
                      <h2 className="page-title">Imágenes de entrenamiento</h2>
                      <p className="home-sub">Imágenes de ejemplo con fines ilustrativos. No son el dataset real de entrenamiento.</p>
                    </div>
                  </div>
                  <TrainingGallery items={TRAINING_SAMPLES} />
                </motion.div>
              )}
            </AnimatePresence>

            <footer className="footer">
              <span><BrandName /></span>
              <span className="muted">HPC 2026 • Detección de personas y color de camiseta</span>
            </footer>
          </motion.section>
        )}
      </AnimatePresence>
    </div>
  );
}

function ResultCard({ item }) {
  const result = item.result;
  return (
    <div className="result-card">
      <div className="result-card-media">
        <ParticleRevealImage src={item.src} alt={item.name} />
      </div>
      <div className="result-card-body">
        <p className="eyebrow">Clasificación</p>
        <h3 className="result-title">{item.name || "Imagen"}</h3>
        {item.loading ? (
          <div className="inline-loader"><PathLoader label="Analizando..." /></div>
        ) : item.error ? (
          <p className="error-banner">{item.error}</p>
        ) : (
          <>
            <p className="result-summary-text">{summaryFor(result)}</p>
            <div className="result-summary">
              <span className="big-number">{result?.people ?? 0}</span>
              <span className="muted">{(result?.people ?? 0) === 1 ? "persona detectada" : "personas detectadas"}</span>
            </div>
            <ModelsPanel result={result} />
          </>
        )}
      </div>
    </div>
  );
}

function BrandName() {
  return (
    <>
      Shi<span className="brand-r">R</span>t H<span className="kb-y">a</span><span className="kb-r">p</span><span className="kb-b">p</span>ens
    </>
  );
}

const MODELS = [
  { key: "ann", name: "ANN" },
  { key: "svm", name: "SVM" },
  { key: "hsv", name: "HSV" },
];

function ModelsPanel({ result }) {
  const dets = result?.detections || [];
  if (!dets.length) return <p className="muted">Sin detecciones.</p>;
  const t = result.timings;
  const pct = (c) => `${Math.round(c * 100)}%`;
  return (
    <div className="models-panel">
      <table className="models-table">
        <thead>
          <tr>
            <th>Persona</th>
            {MODELS.map((m) => <th key={m.key}>{m.name}</th>)}
          </tr>
        </thead>
        <tbody>
          {dets.map((det, i) => (
            <tr key={i}>
              <td>{det.index != null ? det.index + 1 : i + 1}</td>
              {MODELS.map((m) => {
                const p = det.models?.[m.key];
                return (
                  <td key={m.key}>
                    {p ? (
                      <>
                        <span className={`tag ${toneFor(p.label)}`}>{p.label}</span>
                        <span className="conf">{pct(p.confidence)}</span>
                      </>
                    ) : "—"}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      {t && (
        <table className="models-table timings">
          <thead>
            <tr>
              <th>Tiempos</th>
              {MODELS.map((m) => <th key={m.key}>{m.name}</th>)}
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Inferencia</td>
              {MODELS.map((m) => <td key={m.key}>{t.models[m.key].inference_ms.toFixed(2)} ms</td>)}
            </tr>
            <tr>
              <td>Latencia</td>
              {MODELS.map((m) => <td key={m.key}>{t.models[m.key].latency_ms.toFixed(0)} ms</td>)}
            </tr>
          </tbody>
        </table>
      )}
      <p className="muted models-note">
        Inferencia: tiempo del modelo sobre todas las personas del frame. Latencia: detección + recorte + ese modelo
        ({t?.detect_ms?.toFixed(0)} ms de detección compartida). Petición completa desde el navegador: {result.client_ms} ms.
        {result.min_confidence != null && ` Bajo ${pct(result.min_confidence)} de confianza, ANN y SVM reportan "revisar".`}
      </p>
    </div>
  );
}

function TrainingGallery({ items }) {
  const [active, setActive] = useState(0);
  const activeItem = items[active];
  return (
    <div className="training-layout">
      <div className="training-hero">
        <AnimatePresence mode="wait">
          <motion.div
            key={activeItem.id}
            className="training-hero-media"
            initial={{ opacity: 0, scale: 0.98, filter: "blur(8px)" }}
            animate={{ opacity: 1, scale: 1, filter: "blur(0px)" }}
            exit={{ opacity: 0, scale: 1.01, filter: "blur(8px)" }}
            transition={{ duration: 0.45 }}
          >
            <img src={activeItem.src} alt={activeItem.name} />
          </motion.div>
        </AnimatePresence>
        <div className="training-hero-caption">
          <span className={`tag ${toneFor(activeItem.label)}`}>{activeItem.label}</span>
          <span className="muted">{activeItem.name}</span>
        </div>
      </div>
      <div className="training-grid">
        {items.map((item, i) => {
          const distance = Math.abs(i - active);
          const blur = Math.min(6, distance * 1.2);
          const dim = Math.min(0.55, distance * 0.1);
          return (
            <motion.button
              key={item.id}
              className={`training-thumb ${i === active ? "active" : ""}`}
              onClick={() => setActive(i)}
              whileHover={{ y: -4, scale: 1.02 }}
              style={{ filter: `blur(${i === active ? 0 : blur}px) brightness(${1 - (i === active ? 0 : dim)})` }}
            >
              <img src={item.src} alt={item.name} />
            </motion.button>
          );
        })}
      </div>
    </div>
  );
}
