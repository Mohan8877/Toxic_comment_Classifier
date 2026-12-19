import React, { useEffect, useRef } from 'react';

export default function MotionBackground() {
  const canvasRef = useRef(null);

  useEffect(() => {
    const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    let animId;
    let t = 0;

    const resize = () => {
      canvas.width = window.innerWidth;
      canvas.height = window.innerHeight;
    };
    resize();
    window.addEventListener('resize', resize);

    const particles = Array.from({ length: 34 }, () => ({
      x: Math.random(),
      y: Math.random(),
      vx: (Math.random() - 0.5) * 0.00025,
      vy: -0.00015 - Math.random() * 0.00025,
      r: 1 + Math.random() * 1.8,
      alpha: 0.15 + Math.random() * 0.35,
    }));

    const render = () => {
      const w = canvas.width;
      const h = canvas.height;
      ctx.fillStyle = '#000000';
      ctx.fillRect(0, 0, w, h);

      // Subtle flowing dark-crimson energy ribbons
      for (let band = 0; band < 3; band++) {
        ctx.beginPath();
        const baseY = h * (0.28 + band * 0.24);
        ctx.moveTo(0, baseY);
        for (let x = 0; x <= w; x += 48) {
          const wave =
            Math.sin(x * 0.0028 + t * (0.45 + band * 0.15) + band * 2.1) * 42 +
            Math.cos(x * 0.0014 - t * 0.3) * 24;
          ctx.lineTo(x, baseY + wave);
        }
        ctx.strokeStyle =
          band === 1 ? 'rgba(255, 0, 51, 0.08)' : 'rgba(139, 0, 0, 0.11)';
        ctx.lineWidth = band === 1 ? 1.5 : 2.2;
        ctx.stroke();
      }

      // Subtle floating crimson particles
      for (const p of particles) {
        if (!prefersReduced) {
          p.x += p.vx;
          p.y += p.vy;
          if (p.y < -0.02) p.y = 1.02;
          if (p.x < 0) p.x = 1;
          if (p.x > 1) p.x = 0;
        }
        ctx.fillStyle = `rgba(255, 23, 68, ${p.alpha})`;
        ctx.beginPath();
        ctx.arc(p.x * w, p.y * h, p.r, 0, Math.PI * 2);
        ctx.fill();
      }

      if (!prefersReduced) {
        t += 0.012;
        animId = requestAnimationFrame(render);
      }
    };

    render();

    return () => {
      window.removeEventListener('resize', resize);
      if (animId) cancelAnimationFrame(animId);
    };
  }, []);

  return (
    <div
      aria-hidden="true"
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 0,
        pointerEvents: 'none',
        backgroundColor: '#000000',
      }}
    >
      <canvas
        ref={canvasRef}
        style={{ width: '100%', height: '100%', display: 'block', opacity: 0.88 }}
      />
      <div
        style={{
          position: 'absolute',
          inset: 0,
          background:
            'radial-gradient(circle at 50% 18%, rgba(139, 0, 0, 0.14) 0%, rgba(0, 0, 0, 0.72) 65%, #000000 100%)',
        }}
      />
    </div>
  );
}
