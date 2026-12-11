import { useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import "./CircularCarousel.css";

/**
 * Circular/carousel gallery inspired by React Bits CircularCarousel.
 * Shows a ring layout for 4+ images; for <4 shows an interactive row.
 * Click an image to open classification details.
 */
export default function CircularCarousel({
  items = [],
  onSelect,
  selectedId,
  cardWidth = 220,
  aspectRatio = 1,
  speed = 18,
}) {
  const [activeIndex, setActiveIndex] = useState(0);
  const [paused, setPaused] = useState(false);
  const count = items.length;
  const safeCount = Math.max(count, 1);

  useEffect(() => {
    if (count < 4 || paused) return;
    const id = setInterval(() => {
      setActiveIndex((i) => (i + 1) % count);
    }, Math.max(1200, speed * 120));
    return () => clearInterval(id);
  }, [count, paused, speed]);

  useEffect(() => {
    if (count === 0) return;
    // Poner imagen central por defecto cuando hay 3 o más (siempre una en el medio)
    const center = Math.floor(count / 2);
    setActiveIndex(center);
  }, [count]);

  const radius = useMemo(() => Math.max(180, Math.min(cardWidth * (count < 8 ? 1.3 : 1.8), 400)), [cardWidth, count]);

  if (count === 0) {
    return (
      <div className="circular-empty">
        <p>Aún no hay imágenes. Sube fotos para verlas aquí.</p>
      </div>
    );
  }

  // For fewer than 4, show interactive cards row (no carousel motion)
  if (count < 4) {
    return (
      <div className="circular-row">
        {items.map((item) => (
          <motion.button
            key={item.id}
            className={`circular-card flat ${selectedId === item.id ? "selected" : ""}`}
            style={{ width: cardWidth, aspectRatio: String(aspectRatio) }}
            onClick={() => onSelect?.(item)}
            whileHover={{ y: -8, scale: 1.02 }}
            whileTap={{ scale: 0.98 }}
            layout
          >
            <img src={item.src} alt={item.name || "Imagen"} />
            <div className="circular-card-overlay">
              <span className="circular-card-badge">
                {item.loading ? "Analizando..." : item.result?.detections?.[0]?.label || "Lista"}
              </span>
            </div>
          </motion.button>
        ))}
      </div>
    );
  }

  return (
    <div
      className="circular-carousel"
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
    >
      <div className="circular-stage" style={{ minHeight: radius * 1.3 + cardWidth * 0.6, overflow: 'visible' }}>
        {items.map((item, index) => {
          // relative position around the ring
          const offset = (index - activeIndex + count) % count;
          const angle = (offset / count) * Math.PI * 2 - Math.PI / 2;
          const x = Math.cos(angle) * radius;
          const y = Math.sin(angle) * radius * 0.38;
          const z = Math.sin(angle); // front/back
          const scale = 0.78 + ((z + 1) / 2) * 0.28;  // un poco más grande para mejor toque
          const opacity = 0.4 + ((z + 1) / 2) * 0.6; // un poco más visible
          const isFront = offset === 0;
          // Limitar rotate máximo para evitar acumulaciones raras con muchas imágenes
          const maxRotate = 8; // grados máximo
          const rotate = (Math.abs(x) / radius) * maxRotate * (x < 0 ? 1 : -1);

          return (
            <motion.button
              key={item.id}
              className={`circular-card ${isFront ? "front" : ""} ${selectedId === item.id ? "selected" : ""}`}
              style={{ width: cardWidth, aspectRatio: String(aspectRatio) }}
              animate={{
                x,
                y,
                scale,
                opacity,
                zIndex: Math.round((z + 1) * 100),
                rotate: (x / radius) * -6,
              }}
              transition={{ type: "spring", stiffness: 120, damping: 20 }}
              onClick={() => {
                setActiveIndex(index);
                onSelect?.(item);
              }}
              whileHover={{ scale: scale + 0.04 }}
            >
              <img src={item.src} alt={item.name || "Imagen"} />
              <div className="circular-card-overlay">
                <span className="circular-card-badge">
                  {item.loading ? "Analizando..." : item.result?.detections?.[0]?.label || "Lista"}
                </span>
              </div>
            </motion.button>
          );
        })}
      </div>
      <div className="circular-controls">
        <button className="circle-nav" onClick={() => setActiveIndex((i) => (i - 1 + count) % count)} aria-label="Anterior">
          ‹
        </button>
        <div className="circular-dots">
          {items.map((it, i) => (
            <button
              key={it.id}
              className={`c-dot ${i === activeIndex ? "active" : ""}`}
              onClick={() => setActiveIndex(i)}
              aria-label={`Ir a imagen ${i + 1}`}
            />
          ))}
        </div>
        <button className="circle-nav" onClick={() => setActiveIndex((i) => (i + 1) % count)} aria-label="Siguiente">
          ›
        </button>
      </div>
    </div>
  );
}
