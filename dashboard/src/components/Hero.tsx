import { useEffect, useRef } from 'react';
import { motion, useMotionValue, useSpring, animate } from 'framer-motion';
import { ChevronDown, Zap, Brain, BarChart3 } from 'lucide-react';
import type { OptimizationStatus } from '../types';

interface Props { status: OptimizationStatus }

function AnimatedNumber({ value, decimals = 0 }: { value: number; decimals?: number }) {
  const mv = useMotionValue(0);
  const ref = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    const ctrl = animate(mv, value, { duration: 1.6, ease: 'easeOut' });
    const unsub = mv.on('change', (v: number) => {
      if (ref.current) ref.current.textContent = v.toFixed(decimals);
    });
    return () => { ctrl.stop(); unsub(); };
  }, [value]);

  return <span ref={ref}>{(0).toFixed(decimals)}</span>;
}

const STAT_CARDS = [
  { icon: Brain,    label: 'Base Model Params', value: '7.65B',  note: 'Qwen2.5-7B-Instruct' },
  { icon: Zap,      label: 'VRAM Ceiling',       value: '15.5 GB', note: 'RTX 5080 · 17.1 GB total' },
  { icon: BarChart3, label: 'Search Space',      value: '4-Dim',  note: 'rank × alpha × dropout × modules' },
];

export default function Hero({ status }: Props) {
  const mouseX = useMotionValue(0);
  const mouseY = useMotionValue(0);
  const springX = useSpring(mouseX, { stiffness: 40, damping: 20 });
  const springY = useSpring(mouseY, { stiffness: 40, damping: 20 });

  useEffect(() => {
    const h = (e: MouseEvent) => {
      mouseX.set((e.clientX / window.innerWidth - 0.5) * 60);
      mouseY.set((e.clientY / window.innerHeight - 0.5) * 40);
    };
    window.addEventListener('mousemove', h, { passive: true });
    return () => window.removeEventListener('mousemove', h);
  }, []);

  const container = {
    hidden: {},
    show: { transition: { staggerChildren: 0.12 } },
  };
  const item = {
    hidden: { opacity: 0, y: 24 },
    show:   { opacity: 1, y: 0, transition: { duration: 0.7, ease: [0.16, 1, 0.3, 1] } },
  };

  return (
    <section id="hero" className="relative min-h-screen flex flex-col justify-center overflow-hidden">
      {/* Background grid */}
      <div className="absolute inset-0 grid-overlay opacity-60" />

      {/* Gradient orbs — track mouse */}
      <motion.div
        style={{ x: springX, y: springY }}
        className="absolute inset-0 pointer-events-none"
      >
        <div
          className="absolute top-1/4 left-1/3 w-[600px] h-[600px] rounded-full animate-grad-shift"
          style={{
            background: 'radial-gradient(circle, rgba(56,189,248,0.12) 0%, transparent 70%)',
            filter: 'blur(40px)',
          }}
        />
        <div
          className="absolute bottom-1/4 right-1/4 w-[400px] h-[400px] rounded-full animate-orb-float"
          style={{
            background: 'radial-gradient(circle, rgba(99,102,241,0.08) 0%, transparent 70%)',
            filter: 'blur(60px)',
          }}
        />
      </motion.div>

      {/* Scan line */}
      <div className="absolute inset-0 pointer-events-none overflow-hidden">
        <div
          className="absolute left-0 right-0 h-px opacity-30"
          style={{
            background: 'linear-gradient(90deg, transparent, rgba(56,189,248,0.6), transparent)',
            animation: 'scan 6s ease-in-out infinite',
          }}
        />
      </div>

      {/* Content */}
      <div className="relative max-w-7xl mx-auto px-6 pt-32 pb-24">
        <motion.div
          variants={container}
          initial="hidden"
          animate="show"
          className="max-w-4xl"
        >
          {/* Label */}
          <motion.div variants={item} className="flex items-center gap-3 mb-8">
            <div className="label">
              Autonomous Agent · RTX 5080 · Qwen2.5-7B-Instruct
            </div>
            {status.running && (
              <span className="flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-mono
                               bg-warning/10 border border-warning/30 text-warning">
                <span className="w-1.5 h-1.5 rounded-full bg-warning animate-pulse" />
                TRAINING
              </span>
            )}
          </motion.div>

          {/* Headline */}
          <motion.h1
            variants={item}
            className="font-display font-bold leading-[1.05] tracking-tight mb-6"
            style={{ fontSize: 'clamp(48px, 7vw, 92px)' }}
          >
            Hardware-Aware
            <br />
            <span className="text-accent glow-text">Auto-PEFT</span>
            <br />
            <span className="text-[#444]">Agent</span>
          </motion.h1>

          {/* Subtitle */}
          <motion.p
            variants={item}
            className="text-[#666] max-w-xl mb-12 leading-relaxed"
            style={{ fontSize: 'clamp(15px, 2vw, 18px)' }}
          >
            Bayesian-guided LoRA hyperparameter optimization with EIpu acquisition,
            real-time VRAM telemetry, and a dual-head surrogate neural network —
            all running on consumer hardware.
          </motion.p>

          {/* CTA row */}
          <motion.div variants={item} className="flex items-center gap-4 mb-20">
            <a
              href="#optimization"
              className="flex items-center gap-2 px-5 py-2.5 rounded-lg text-sm font-medium
                         bg-accent text-[#030303] hover:bg-white transition-all duration-200
                         shadow-[0_0_30px_rgba(56,189,248,0.35)] hover:shadow-[0_0_40px_rgba(56,189,248,0.5)]"
            >
              View Results
            </a>
            <a
              href="#architecture"
              className="flex items-center gap-2 px-5 py-2.5 rounded-lg text-sm font-medium
                         glass border hover:border-white/20 transition-all duration-200"
            >
              Architecture
            </a>
          </motion.div>

          {/* Stat cards */}
          <motion.div
            variants={container}
            className="grid grid-cols-1 sm:grid-cols-3 gap-4"
          >
            {STAT_CARDS.map(({ icon: Icon, label, value, note }) => (
              <motion.div
                key={label}
                variants={item}
                whileHover={{ y: -3, borderColor: 'rgba(56,189,248,0.3)' }}
                className="glass rounded-xl p-5 border transition-all duration-300"
              >
                <div className="flex items-center gap-2 mb-3">
                  <Icon size={14} className="text-accent" />
                  <span className="label">{label}</span>
                </div>
                <div className="font-display font-semibold text-2xl text-white mb-1">{value}</div>
                <div className="text-[11px] text-[#555]">{note}</div>
              </motion.div>
            ))}
          </motion.div>
        </motion.div>
      </div>

      {/* Live VRAM badge — bottom right */}
      <motion.div
        initial={{ opacity: 0, x: 20 }}
        animate={{ opacity: 1, x: 0 }}
        transition={{ delay: 1.2, duration: 0.6 }}
        className="absolute bottom-12 right-8 glass rounded-xl p-4 border"
      >
        <div className="label mb-2">GPU · Live</div>
        <div className="font-mono text-xs text-[#666] mb-2">{status.gpu.name.replace(/laptop gpu/i, '').replace(/\s+/g, ' ').trim()}</div>
        <div className="flex items-baseline gap-1">
          <span className="font-display font-semibold text-lg text-accent">
            <AnimatedNumber value={status.gpu.vram_used_gb} decimals={2} />
          </span>
          <span className="font-mono text-xs text-[#444]">/ {status.gpu.vram_total_gb} GB</span>
        </div>
        <div className="mt-2 h-1 rounded-full bg-white/5 overflow-hidden">
          <motion.div
            className="h-full rounded-full"
            style={{
              background: status.gpu.vram_used_gb / status.gpu.vram_total_gb > 0.9
                ? '#f87171'
                : status.gpu.vram_used_gb / status.gpu.vram_total_gb > 0.75
                ? '#fb923c'
                : '#38bdf8',
            }}
            animate={{ width: `${(status.gpu.vram_used_gb / status.gpu.vram_total_gb) * 100}%` }}
            transition={{ duration: 0.8, ease: 'easeOut' }}
          />
        </div>
      </motion.div>

      {/* Scroll indicator */}
      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 1.8 }}
        className="absolute bottom-8 left-1/2 -translate-x-1/2 flex flex-col items-center gap-1"
      >
        <motion.div animate={{ y: [0, 6, 0] }} transition={{ repeat: Infinity, duration: 1.8 }}>
          <ChevronDown size={16} className="text-[#333]" />
        </motion.div>
      </motion.div>
    </section>
  );
}
