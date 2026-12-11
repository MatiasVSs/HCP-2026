import { useEffect, useRef, useState } from "react";
import "./ParticleRevealImage.css";

/**
 * Inspired by Motion's Three.js TSL particle morph example.
 * Lightweight 2D-canvas particle reveal (no Three.js dependency) for broad compatibility.
 */
export default function ParticleRevealImage({ src, alt = "" }) {
  const wrapRef = useRef(null);
  const canvasRef = useRef(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    let raf = 0;
    let cancelled = false;
    setReady(false);
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.src = src;
    img.onload = () => {
      if (cancelled) return;
      const wrap = wrapRef.current;
      const canvas = canvasRef.current;
      if (!wrap || !canvas) return;
      const w = wrap.clientWidth || 600;
      const h = wrap.clientHeight || 420;
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");

      // draw image to offscreen to sample colors
      const off = document.createElement("canvas");
      const sampleW = 90;
      const sampleH = Math.max(40, Math.round(sampleW * (h / w)));
      off.width = sampleW;
      off.height = sampleH;
      const octx = off.getContext("2d");
      octx.drawImage(img, 0, 0, sampleW, sampleH);
      const data = octx.getImageData(0, 0, sampleW, sampleH).data;

      const particles = [];
      for (let y = 0; y < sampleH; y++) {
        for (let x = 0; x < sampleW; x++) {
          const i = (y * sampleW + x) * 4;
          const a = data[i + 3];
          if (a < 20) continue;
          // keep some particles for perf
          if ((x + y) % 2 !== 0) continue;
          const tx = (x / (sampleW - 1)) * w;
          const ty = (y / (sampleH - 1)) * h;
          const angle = Math.random() * Math.PI * 2;
          const r = Math.max(w, h) * (0.3 + Math.random() * 0.7);
          particles.push({
            x: w / 2 + Math.cos(angle) * r,
            y: h / 2 + Math.sin(angle) * r,
            tx,
            ty,
            r: data[i],
            g: data[i + 1],
            b: data[i + 2],
            s: 1.5 + Math.random() * 1.8,
          });
        }
      }

      const start = performance.now();
      const duration = 1400;
      const draw = (now) => {
        if (cancelled) return;
        const p = Math.min(1, (now - start) / duration);
        // ease out cubic
        const e = 1 - Math.pow(1 - p, 3);
        ctx.clearRect(0, 0, w, h);
        // faint target image fades in near end
        ctx.globalAlpha = p > 0.75 ? (p - 0.75) / 0.25 : 0;
        ctx.drawImage(img, 0, 0, w, h);
        ctx.globalAlpha = 1;

        for (const pt of particles) {
          const px = pt.x + (pt.tx - pt.x) * e;
          const py = pt.y + (pt.ty - pt.y) * e;
          ctx.fillStyle = `rgb(${pt.r},${pt.g},${pt.b})`;
          ctx.fillRect(px, py, pt.s, pt.s);
        }

        if (p < 1) {
          raf = requestAnimationFrame(draw);
        } else {
          ctx.clearRect(0, 0, w, h);
          ctx.drawImage(img, 0, 0, w, h);
          setReady(true);
        }
      };
      raf = requestAnimationFrame(draw);
    };
    img.onerror = () => setReady(true);
    return () => { cancelled = true; cancelAnimationFrame(raf); };
  }, [src]);

  return (
    <div ref={wrapRef} className="particle-image-wrap">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={src} alt={alt} className={`particle-image ${ready ? "show" : ""}`} />
      <canvas ref={canvasRef} className={`particle-canvas ${ready ? "hide" : ""}`} />
    </div>
  );
}
