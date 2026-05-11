import { motion } from 'framer-motion';
import { TrendingDown, Layers, Award, Thermometer } from 'lucide-react';
import type { OptimizationStatus } from '../types';

interface Props { status: OptimizationStatus }

export default function StatusBar({ status }: Props) {
  const pct = status.total_trials > 0
    ? (status.completed_trials / status.total_trials) * 100
    : 0;

  const metrics = [
    {
      icon:  TrendingDown,
      label: 'Best Perplexity',
      value: status.best_perplexity != null
        ? status.best_perplexity.toFixed(4)
        : '—',
      color: 'text-success',
    },
    {
      icon:  Layers,
      label: 'Trials Complete',
      value: `${status.completed_trials} / ${status.total_trials}`,
      color: 'text-accent',
    },
    {
      icon:  Award,
      label: 'Pareto Configs',
      value: status.pareto_size.toString(),
      color: 'text-accent',
    },
    {
      icon:  Thermometer,
      label: 'GPU Temp',
      value: status.gpu.temperature_c > 0 ? `${status.gpu.temperature_c}°C` : '—',
      color: status.gpu.temperature_c > 80 ? 'text-danger' : 'text-[#888]',
    },
  ];

  return (
    <section id="system" className="relative border-t border-b border-white/5 bg-[#050505]">
      <div className="max-w-7xl mx-auto px-6 py-6">
        {/* Progress bar */}
        <div className="mb-5">
          <div className="flex items-center justify-between mb-2">
            <span className="label">Bayesian Optimization Progress</span>
            <span className="font-mono text-[11px] text-[#555]">
              {pct.toFixed(1)}%
            </span>
          </div>
          <div className="h-0.5 bg-white/5 rounded-full overflow-hidden">
            <motion.div
              className="h-full rounded-full"
              style={{
                background: 'linear-gradient(90deg, #38bdf8, #818cf8)',
                boxShadow: '0 0 12px rgba(56,189,248,0.5)',
              }}
              animate={{ width: `${pct}%` }}
              transition={{ duration: 1, ease: 'easeOut' }}
            />
          </div>
        </div>

        {/* Metric cards */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          {metrics.map(({ icon: Icon, label, value, color }, i) => (
            <motion.div
              key={label}
              initial={{ opacity: 0, y: 12 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true }}
              transition={{ delay: i * 0.07, duration: 0.5 }}
              className="glass rounded-xl p-4 border group hover:border-white/15 transition-all duration-300"
            >
              <div className="flex items-center gap-2 mb-2">
                <Icon size={12} className="text-[#555] group-hover:text-accent transition-colors duration-200" />
                <span className="label">{label}</span>
              </div>
              <div className={`font-display font-semibold text-xl ${color}`}>{value}</div>
            </motion.div>
          ))}
        </div>

        {/* Running indicator */}
        {status.running && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            className="mt-4 flex items-center gap-2 text-[11px] font-mono text-accent"
          >
            <div className="flex gap-0.5">
              {[0,1,2].map(i => (
                <motion.div
                  key={i}
                  className="w-0.5 h-3 bg-accent rounded-full"
                  animate={{ scaleY: [0.4, 1, 0.4] }}
                  transition={{ repeat: Infinity, duration: 0.8, delay: i * 0.15 }}
                />
              ))}
            </div>
            Training in progress · PID {status.pid}
          </motion.div>
        )}
      </div>
    </section>
  );
}
