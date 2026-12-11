import { useEffect, useRef, useState } from "react";

/**
 * GradientASCII - Renderiza ASCII art con gradiente de colores en un canvas.
 * Props inspiradas del snippet del usuario.
 */
export default function GradientASCII({
  colors = ["#1e3fd8", "#f6f8ff", "#a5d8ff", "#38bdf8"],
  shape = "horizon",
  characters = " =+xX0S8#@",
  cellSize = 18,
  density = 0.8,
  glyphOpacity = 0.85,
  glow = 0.2,
  depthOfField = 0,
  flicker = 0.2,
  softness = 0.5,
  scale = 1,
  flow = 0.5,
  speed = 1,
  gradientOpacity = 0.9,
  grain = 0.08,
  variation = 0,
  mouseInteraction = true,
  scrambleRadius = 0.1,
  clickEffect = "wave",
  intro = true,
  lightMode = false,
}) {
  const canvasRef = useRef(null);
  const [t, setT] = useState(0);
  const mouseRef = useRef({ x: 0.5, y: 0.5 });

  useEffect(() => {
    setT(0);
  }, [intro]); // reset en intro

  useEffect(() => {
    let raf = 0;
    const start = performance.now();
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext("2d");
    const resize = () => {
      const { width, height } = canvas.getBoundingClientRect();
      canvas.width = width;
      canvas.height = height;
    };
    resize();
    window.addEventListener("resize", resize);

    const onMove = (e) => {
      if (!mouseInteraction) return;
      const r = canvas.getBoundingClientRect();
      mouseRef.current.x = (e.clientX - r.left) / r.width;
      mouseRef.current.y = (e.clientY - r.top) / r.height;
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseleave", () => {
      mouseRef.current.x = 0.5;
      mouseRef.current.y = 0.5;
    });

    const draw = () => {
      const now = performance.now();
      const dt = (now - start) / 1000;
      setT((t) => t + dt * speed);

      const elapsed = t;
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      // Background
      ctx.fillStyle = lightMode ? "#e0f7fa" : "#1a1a2e";
      ctx.fillRect(0, 0, w, h);

      // Dynamic bg color blend
      const gradient = ctx.createLinearGradient(0, 0, w, h);
      gradient.addColorStop(0, colors[0]);
      gradient.addColorStop(1, colors[colors.length - 1]);
      ctx.fillStyle = gradient;
      ctx.globalAlpha = 0.3;
      ctx.fillRect(0, 0, w, h);
      ctx.globalAlpha = 1;

      // ASCII art generation
      const cols = Math.floor(w / cellSize);
      const rows = Math.floor(h / cellSize);
      const total = cols * rows;

      // Create pixel data based on gradient/noise
      const pixels = new Uint8Array(total);
      for (let i = 0; i < total; i++) {
        let val = 0;
        // Simple wave-based pattern for "horizon" shape
        if (shape === "horizon") {
          const cx = cols / 2;
          const cy = rows / 2;
          const dx = (i % cols) - cx;
          const dy = Math.floor(i / cols) - cy;
          val = Math.abs(dy) / rows; // horizontal gradient
          // Add some noise/animation
          val += Math.sin(elapsed * 3 + i * 0.3) * flicker * 0.1;
          val += Math.random() * grain;
        } else {
          val = Math.random();
        }
        pixels[i] = Math.min(1, Math.max(0, val));
      }

      // Map pixels to characters
      const chars = characters.split("");
      const charLen = chars.length;

      ctx.fillStyle = lightMode ? "#000" : "#fff";
      ctx.textBaseline = "top";
      ctx.font = `${cellSize - 2}px monospace`;

      for (let i = 0; i < total; i++) {
        const x = (i % cols) * cellSize;
        const y = Math.floor(i / cols) * cellSize;
        const alpha = pixels[i] * glyphOpacity * gradientOpacity;

        // Glow effect (simple blur)
        if (glow > 0) {
          ctx.shadowColor = colors[0];
          ctx.shadowBlur = cellSize * glow;
        } else {
          ctx.shadowBlur = 0;
        }

        const charIndex = Math.floor(pixels[i] * (charLen - 1));
        const char = chars[charIndex];

        // Variation/animation
        const finalAlpha = alpha;
        ctx.fillStyle = ctx.fillStyle; // keep current
        ctx.fillStyle = `rgba(${hexToRgb(colors[0])}, ${finalAlpha})`;
        ctx.fillText(char, x, y);
      }

      ctx.shadowBlur = 0;

      raf = requestAnimationFrame(draw);
    };

    raf = requestAnimationFrame(draw);

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", resize);
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseleave", () => {
        mouseRef.current.x = 0.5;
        mouseRef.current.y = 0.5;
      });
    };
  }, [colors, shape, characters, cellSize, density, glyphOpacity, glow, depthOfField, flicker, softness, scale, flow, speed, gradientOpacity, grain, variation, mouseInteraction, scrambleRadius, clickEffect, intro, lightMode]);

  // Helper: hex to rgb
  function hexToRgb(hex) {
    const result = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex);
    if (!result) return "0,0,0";
    return `${parseInt(result[1], 16)}, ${parseInt(result[2], 16)}, ${parseInt(result[3], 16)}`;
  }

  return <canvas ref={canvasRef} className="gradient-ascii" width="100%" height="100%" style={{ display: "block" }} />;
}
