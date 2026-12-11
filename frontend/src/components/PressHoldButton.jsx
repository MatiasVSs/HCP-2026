import { useRef, useState } from "react";
import { animate, motion, useMotionValue, useTransform } from "motion/react";
import "./PressHoldButton.css";

/**
 * Inspired by Motion's press-hold example.
 * Hold to confirm action (used to start live video).
 */
export default function PressHoldButton({ onComplete, label = "Mantén para iniciar", holdMs = 1200, disabled = false }) {
  const progress = useMotionValue(0);
  const timerRef = useRef(null);
  const [state, setState] = useState("idle"); // idle | holding | done

  const circumference = 2 * Math.PI * 28;
  const dashOffset = useTransform(progress, [0, 1], [circumference, 0]);
  const ringScale = useTransform(progress, [0, 1], [1, 1.08]);

  const start = (e) => {
    if (disabled) return;
    e.preventDefault();
    setState("holding");
    const startTime = performance.now();
    const tick = () => {
      const p = Math.min(1, (performance.now() - startTime) / holdMs);
      progress.set(p);
      if (p >= 1) {
        setState("done");
        navigator.vibrate?.(10);
        onComplete?.();
        // reset after a moment
        setTimeout(() => {
          progress.set(0);
          setState("idle");
        }, 600);
        return;
      }
      timerRef.current = requestAnimationFrame(tick);
    };
    timerRef.current = requestAnimationFrame(tick);
  };

  const cancel = () => {
    if (timerRef.current) cancelAnimationFrame(timerRef.current);
    timerRef.current = null;
    if (state === "holding") {
      animate(progress, 0, { type: "spring", stiffness: 300, damping: 30 });
      setState("idle");
    }
  };

  return (
    <button
      className={`press-hold ${state} ${disabled ? "disabled" : ""}`}
      onPointerDown={start}
      onPointerUp={cancel}
      onPointerLeave={cancel}
      onPointerCancel={cancel}
      disabled={disabled}
      type="button"
    >
      <motion.span className="press-hold-ring-wrap" style={{ scale: ringScale }}>
        <svg className="press-hold-ring" width="72" height="72" viewBox="0 0 72 72" aria-hidden="true">
          <circle className="ph-track" cx="36" cy="36" r="28" />
          <motion.circle
            className="ph-progress"
            cx="36"
            cy="36"
            r="28"
            style={{ strokeDasharray: circumference, strokeDashoffset: dashOffset }}
          />
        </svg>
        <span className="press-hold-core" aria-hidden="true">
          <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
            <path d="M8 5l9 7-9 7V5z" fill="currentColor" />
          </svg>
        </span>
      </motion.span>
      <span className="press-hold-text">
        {state === "done" ? "Iniciando..." : state === "holding" ? "Sostén..." : label}
      </span>
    </button>
  );
}
