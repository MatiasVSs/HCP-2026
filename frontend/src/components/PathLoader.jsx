import { useEffect, useRef, useState } from "react";
import { animate } from "motion";
import "./PathLoader.css";

/**
 * Inspired by Motion's svg path offset loop example.
 * Used as loading indicator while images/video are being analyzed.
 */
export default function PathLoader({ label = "Analizando..." }) {
  const segRef = useRef(null);
  const [offset, setOffset] = useState("0.00");

  useEffect(() => {
    const segment = segRef.current;
    if (!segment) return;
    const duration = 2.2;
    animate(segment, { pathLength: 0.28 }, { duration: 0 });
    const controls = animate(
      segment,
      { pathOffset: [0, 1] },
      { duration, ease: "linear", repeat: Infinity }
    );
    let raf = 0;
    const tick = () => {
      const t = (controls.time / duration) % 1;
      setOffset(t.toFixed(2));
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => {
      controls.stop();
      cancelAnimationFrame(raf);
    };
  }, []);

  return (
    <div className="path-loader" role="status" aria-live="polite">
      <svg className="path-loader-svg" viewBox="0 0 480 240" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <linearGradient id="loaderGrad" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#c084fc" />
            <stop offset="50%" stopColor="#ef5a3c" />
            <stop offset="100%" stopColor="#f6c6ff" />
          </linearGradient>
        </defs>
        <path
          className="path-loader-track"
          d="M48,120 C48,24 168,24 240,120 C312,216 432,216 432,120 C432,24 312,24 240,120 C168,216 48,216 48,120 Z"
        />
        <path
          ref={segRef}
          className="path-loader-seg"
          d="M48,120 C48,24 168,24 240,120 C312,216 432,216 432,120 C432,24 312,24 240,120 C168,216 48,216 48,120 Z"
          stroke="url(#loaderGrad)"
        />
      </svg>
      <div className="path-loader-meta">
        <span className="path-loader-label">{label}</span>
        <span className="path-loader-num">{offset}</span>
      </div>
    </div>
  );
}
