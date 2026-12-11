import { useEffect, useRef } from "react";
import "./LineWaves.css";

/**
 * Lightweight canvas-based line waves inspired by React Bits LineWaves.
 * Keeps the same prop names used by the user snippet for easy tweaking.
 */
export default function LineWaves({
  color1 = "#ffffff",
  color2 = "#c084fc",
  color3 = "#ffffff",
  speed = 0.3,
  lineCount = 72,
  lineWidth = 1.3,
  highlight = 1,
  warpIntensity = 1,
  rotation = -33,
  enableMouseInteraction = true,
  colorCycleSpeed = 1,
  glow = 0.6,
  brightness = 1,
  highlightWidth = 1,
  warpScale = 1,
  edgeFade = 0,
  mouseInfluence = 2,
  clickRipple = true,
  intro = true,
  lightMode = false,
  opacity = 1,
  className = "",
}) {
  const canvasRef = useRef(null);
  const mouseRef = useRef({ x: 0.5, y: 0.5, tx: 0.5, ty: 0.5, down: 0, ripples: [] });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    let raf = 0;
    let t = 0;
    let start = performance.now();

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const resize = () => {
      const { width, height } = canvas.getBoundingClientRect();
      canvas.width = Math.max(1, Math.floor(width * dpr));
      canvas.height = Math.max(1, Math.floor(height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(canvas);

    const updateTarget = (clientX, clientY) => {
      const r = canvas.getBoundingClientRect();
      if (!r.width || !r.height) return;
      mouseRef.current.tx = (clientX - r.left) / r.width;
      mouseRef.current.ty = (clientY - r.top) / r.height;
    };

    const onMove = (e) => {
      if (!enableMouseInteraction) return;
      updateTarget(e.clientX, e.clientY);
    };
    const onLeave = () => {
      mouseRef.current.tx = 0.5;
      mouseRef.current.ty = 0.5;
    };
    const onDown = (e) => {
      if (!clickRipple) return;
      if (e.target && e.target.closest && e.target.closest("button,a,input,select,textarea")) return;
      const r = canvas.getBoundingClientRect();
      const x = (e.clientX - r.left) / r.width;
      const y = (e.clientY - r.top) / r.height;
      // only ripple when interacting over/near the canvas area
      if (x < -0.1 || x > 1.1 || y < -0.1 || y > 1.1) return;
      mouseRef.current.ripples.push({ x, y, age: 0 });
      mouseRef.current.down = 1;
    };
    const onUp = () => {
      mouseRef.current.down = 0;
    };

    // Listen on window so interaction still works when content overlays the canvas.
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerdown", onDown);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("blur", onLeave);
    document.addEventListener("mouseleave", onLeave);

    const lerp = (a, b, n) => a + (b - a) * n;

    const parseColor = (hex, alpha = 1) => {
      const h = hex.replace("#", "");
      const full = h.length === 3 ? h.split("").map((c) => c + c).join("") : h;
      const num = parseInt(full, 16);
      const r = (num >> 16) & 255;
      const g = (num >> 8) & 255;
      const b = num & 255;
      return `rgba(${r},${g},${b},${alpha})`;
    };

    const draw = () => {
      const { width, height } = canvas.getBoundingClientRect();
      ctx.clearRect(0, 0, width, height);

      // Background
      ctx.fillStyle = lightMode ? "#f7f2fb" : "#120f16";
      ctx.fillRect(0, 0, width, height);

      const m = mouseRef.current;
      m.x = lerp(m.x, m.tx, 0.06);
      m.y = lerp(m.y, m.ty, 0.06);
      m.ripples = m.ripples.filter((r) => r.age < 1.4);
      m.ripples.forEach((r) => (r.age += 0.012));

      const elapsed = (performance.now() - start) / 1000;
      const introFactor = intro ? Math.min(1, elapsed / 1.2) : 1;
      t += 0.008 * speed * 60;

      ctx.save();
      ctx.translate(width / 2, height / 2);
      ctx.rotate((rotation * Math.PI) / 180);
      ctx.translate(-width / 2, -height / 2);

      const spacing = (height * 1.35) / lineCount;
      const offsetY = -height * 0.18;
      const mid = (lineCount - 1) / 2;
      const cycle = t * 0.015 * colorCycleSpeed;

      for (let i = 0; i < lineCount; i++) {
        const p = i / (lineCount - 1);
        const yBase = offsetY + i * spacing;
        const distFromMid = Math.abs(i - mid) / mid;
        const fade = edgeFade > 0 ? 1 - distFromMid * edgeFade : 1;
        const isHighlight = Math.abs(i - mid) < lineCount * 0.06 * highlight;

        const colorMix = (Math.sin(cycle + p * Math.PI * 2) + 1) / 2;
        const baseColor = colorMix < 0.5 ? color1 : color3;
        const alt = color2;
        const useAlt = Math.sin(p * 6 + cycle * 1.5) > 0.55;
        const stroke = isHighlight ? alt : useAlt ? baseColor : colorMix < 0.5 ? color3 : color1;

        ctx.beginPath();
        const segments = 120;
        for (let s = 0; s <= segments; s++) {
          const x = (s / segments) * width;
          const nx = x / width;
          const ny = yBase / height;

          // Mouse influence
          const dx = nx - m.x;
          const dy = ny - m.y;
          const mdist = Math.sqrt(dx * dx + dy * dy);
          const mouseWarp =
            enableMouseInteraction && mouseInfluence > 0
              ? Math.exp(-mdist * 4.5) * (m.y - 0.5) * 70 * mouseInfluence
              : 0;

          let rippleWarp = 0;
          for (const r of m.ripples) {
            const drx = nx - r.x;
            const dry = ny - r.y;
            const dr = Math.sqrt(drx * drx + dry * dry);
            const wave = Math.sin(dr * 28 - r.age * 8) * Math.exp(-dr * 4) * Math.exp(-r.age * 1.8);
            rippleWarp += wave * 18;
          }

          const wave1 = Math.sin(nx * (3.2 * warpScale) + t * 0.02 + i * 0.18) * 18 * warpIntensity;
          const wave2 = Math.sin(nx * (7.5 * warpScale) - t * 0.015 + i * 0.08) * 8 * warpIntensity;
          const wave3 = Math.cos(nx * (1.4 * warpScale) + t * 0.01 + i * 0.25) * 14 * warpIntensity;
          const y = yBase + (wave1 + wave2 + wave3 + mouseWarp + rippleWarp) * introFactor;

          if (s === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }

        const alpha = Math.max(0, Math.min(1, (isHighlight ? 0.9 : 0.35 + (1 - distFromMid) * 0.25) * fade * opacity * brightness));
        ctx.strokeStyle = parseColor(stroke, alpha);
        ctx.lineWidth = (isHighlight ? lineWidth * (1 + highlightWidth * 0.6) : lineWidth) * (0.75 + (1 - distFromMid) * 0.4);
        ctx.shadowBlur = isHighlight ? 18 * glow : 8 * glow;
        ctx.shadowColor = parseColor(alt, 0.45 * glow * brightness);
        ctx.stroke();
      }
      ctx.restore();

      // soft vignette
      const g = ctx.createRadialGradient(width * 0.5, height * 0.45, Math.min(width, height) * 0.1, width * 0.5, height * 0.5, Math.max(width, height) * 0.75);
      g.addColorStop(0, "rgba(0,0,0,0)");
      g.addColorStop(1, lightMode ? "rgba(245,240,248,0.25)" : "rgba(10,8,12,0.45)");
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, width, height);

      raf = requestAnimationFrame(draw);
    };

    raf = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerdown", onDown);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("blur", onLeave);
      document.removeEventListener("mouseleave", onLeave);
    };
  }, [color1, color2, color3, speed, lineCount, lineWidth, highlight, warpIntensity, rotation, enableMouseInteraction, colorCycleSpeed, glow, brightness, highlightWidth, warpScale, edgeFade, mouseInfluence, clickRipple, intro, lightMode, opacity]);

  return <canvas ref={canvasRef} className={`line-waves ${className}`.trim()} />;
}
