import { useEffect, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { Activity, Play, Square, Cpu } from 'lucide-react';
import type { OptimizationStatus } from '../types';

interface Props {
  status:          OptimizationStatus;
  apiOnline:       boolean;
  onRun:           () => void;
  onStop:          () => void;
}

export default function Nav({ status, apiOnline, onRun, onStop }: Props) {
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const handler = () => setScrolled(window.scrollY > 40);
    window.addEventListener('scroll', handler, { passive: true });
    return () => window.removeEventListener('scroll', handler);
  }, []);

  const links = ['System', 'Optimization', 'Trials', 'Benchmarks', 'Conclusion', 'Architecture', 'Hardware'];

  return (
    <motion.nav
      initial={{ y: -20, opacity: 0 }}
      animate={{ y: 0, opacity: 1 }}
      transition={{ duration: 0.6, ease: 'easeOut' }}
      className={`fixed top-0 left-0 right-0 z-50 transition-all duration-300 ${
        scrolled
          ? 'bg-[#030303]/90 backdrop-blur-xl border-b border-white/5'
          : 'bg-transparent'
      }`}
    >
      <div className="max-w-7xl mx-auto px-6 h-[72px] flex items-center justify-between">
        {/* Logo */}
        <a href="#hero" className="flex items-center gap-2.5 group">
          <div className="w-7 h-7 relative">
            <div className="absolute inset-0 rounded-full bg-accent/20 animate-pulse-slow" />
            <Cpu size={18} className="absolute inset-0 m-auto text-accent" />
          </div>
          <span className="font-display font-semibold text-[15px] tracking-tight">
            AUTO<span className="text-accent">PEFT</span>
          </span>
        </a>

        {/* Links */}
        <nav className="hidden md:flex items-center gap-7">
          {links.map(link => (
            <a
              key={link}
              href={`#${link.toLowerCase()}`}
              className="text-[13px] text-[#666] hover:text-white transition-colors duration-200"
            >
              {link}
            </a>
          ))}
        </nav>

        {/* Right CTA */}
        <div className="flex items-center gap-3">
          {/* API status dot */}
          <div className="hidden sm:flex items-center gap-1.5">
            <div className={`w-1.5 h-1.5 rounded-full ${
              apiOnline
                ? status.running
                  ? 'bg-warning animate-pulse'
                  : 'bg-success'
                : 'bg-[#444]'
            }`} />
            <span className="font-mono text-[10px] text-[#555] uppercase tracking-widest">
              {!apiOnline ? 'offline' : status.running ? 'training' : 'idle'}
            </span>
          </div>

          <AnimatePresence mode="wait">
            {status.running ? (
              <motion.button
                key="stop"
                initial={{ opacity: 0, scale: 0.9 }}
                animate={{ opacity: 1, scale: 1 }}
                exit={{ opacity: 0, scale: 0.9 }}
                onClick={onStop}
                className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-[12px] font-medium
                           bg-danger/10 border border-danger/30 text-danger hover:bg-danger/20
                           transition-all duration-200"
              >
                <Square size={11} />
                Stop
              </motion.button>
            ) : (
              <motion.button
                key="run"
                initial={{ opacity: 0, scale: 0.9 }}
                animate={{ opacity: 1, scale: 1 }}
                exit={{ opacity: 0, scale: 0.9 }}
                onClick={onRun}
                whileHover={{ scale: 1.03 }}
                whileTap={{ scale: 0.97 }}
                className="flex items-center gap-1.5 px-4 py-1.5 rounded-lg text-[12px] font-medium
                           bg-accent text-[#030303] hover:bg-white
                           transition-all duration-200 shadow-[0_0_20px_rgba(56,189,248,0.3)]"
              >
                <Play size={11} fill="currentColor" />
                Run 30 Trials
              </motion.button>
            )}
          </AnimatePresence>

          <div className="hidden sm:flex items-center gap-1.5 font-mono text-[10px] text-[#444]">
            <Activity size={11} />
            {status.completed_trials}/{status.total_trials}
          </div>
        </div>
      </div>
    </motion.nav>
  );
}
