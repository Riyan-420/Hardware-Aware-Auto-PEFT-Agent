import { motion } from 'framer-motion';
import type { GPUInfo } from '../types';

interface Props { gpu: GPUInfo }

function VRAMRing({ used, total }: { used: number; total: number }) {
  const pct = used / total;
  const r   = 52;
  const circ = 2 * Math.PI * r;
  const color = pct > 0.9 ? '#f87171' : pct > 0.75 ? '#fb923c' : '#38bdf8';

  return (
    <div className="relative w-32 h-32 flex items-center justify-center">
      <svg width={128} height={128} className="absolute inset-0 -rotate-90">
        <circle cx={64} cy={64} r={r} fill="none" stroke="rgba(255,255,255,0.05)" strokeWidth={8} />
        <motion.circle
          cx={64} cy={64} r={r}
          fill="none"
          stroke={color}
          strokeWidth={8}
          strokeLinecap="round"
          strokeDasharray={circ}
          style={{ filter: `drop-shadow(0 0 8px ${color})` }}
          animate={{ strokeDashoffset: circ * (1 - pct) }}
          transition={{ duration: 1.2, ease: 'easeOut' }}
        />
      </svg>
      <div className="text-center">
        <div className="font-mono font-semibold text-base" style={{ color }}>
          {used.toFixed(1)}
        </div>
        <div className="font-mono text-[9px] text-[#444]">/ {total} GB</div>
      </div>
    </div>
  );
}

const SPECS = [
  {
    title:    'NVIDIA RTX 5080',
    subtitle: 'Blackwell sm_120 Architecture',
    color:    '#38bdf8',
    rows: [
      ['Architecture', 'Blackwell (sm_120)'],
      ['VRAM',         '17.1 GB GDDR7'],
      ['CUDA Cores',   '~10 240'],
      ['Tensor Cores', '5th-gen'],
      ['BF16 Support', 'Native'],
      ['VRAM Ceiling', '15.5 GB (enforced)'],
    ],
  },
  {
    title:    'Intel Core Ultra 9',
    subtitle: 'NPU + P-cores + E-cores',
    color:    '#818cf8',
    rows: [
      ['Family',       'Meteor Lake'],
      ['RAM',          '32 GB DDR5'],
      ['CPU Offload',  'paged_adamw_8bit'],
      ['Optimizer',    'AdamW states → DDR5'],
      ['NPU',          'AI Boost (INT8/FP16)'],
      ['Export',       'IPEX-LLM / Ollama'],
    ],
  },
  {
    title:    'Training Stack',
    subtitle: 'Full PEFT optimization suite',
    color:    '#34d399',
    rows: [
      ['Base Model',   'Qwen2.5-7B-Instruct'],
      ['Quantization', '4-bit NF4 (bitsandbytes)'],
      ['Fine-tuning',  'LoRA via Unsloth 2x'],
      ['Optimizer',    'BoTorch GP + EIpu'],
      ['Surrogate',    'MLP + GRU dual-head'],
      ['Torch',        '2.11.0+cu128'],
    ],
  },
];

export default function HardwareSection({ gpu }: Props) {
  return (
    <section id="hardware" className="py-24 border-t border-white/5">
      <div className="max-w-7xl mx-auto px-6">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="mb-12"
        >
          <div className="label mb-3">Infrastructure · Hardware</div>
          <h2 className="font-display font-semibold tracking-tight"
              style={{ fontSize: 'clamp(28px, 4vw, 48px)' }}>
            Target Platform
          </h2>
        </motion.div>

        {/* Live GPU panel */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="glass rounded-2xl border mb-6 p-6 flex flex-col sm:flex-row
                     items-center gap-8"
        >
          <VRAMRing used={gpu.vram_used_gb} total={gpu.vram_total_gb} />
          <div className="flex-1">
            <div className="label mb-2">Live GPU · {gpu.name.replace(/laptop gpu/i, '').replace(/\s+/g, ' ').trim()}</div>
            <div className="grid grid-cols-3 gap-4">
              {[
                { label: 'VRAM Used', value: `${gpu.vram_used_gb.toFixed(2)} GB`, color: 'text-accent' },
                { label: 'GPU Utilization', value: `${gpu.utilization_pct}%`, color: 'text-success' },
                { label: 'Temperature', value: gpu.temperature_c > 0 ? `${gpu.temperature_c}°C` : '—',
                  color: gpu.temperature_c > 80 ? 'text-danger' : 'text-[#888]' },
              ].map(({ label, value, color }) => (
                <div key={label}>
                  <div className="font-mono text-[10px] text-[#444] mb-1">{label}</div>
                  <div className={`font-display font-semibold text-lg ${color}`}>{value}</div>
                </div>
              ))}
            </div>
          </div>
        </motion.div>

        {/* Spec cards */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          {SPECS.map(({ title, subtitle, color, rows }, i) => (
            <motion.div
              key={title}
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true }}
              transition={{ delay: i * 0.1 }}
              whileHover={{ y: -4 }}
              className="glass rounded-2xl border p-6 transition-all duration-300"
              style={{ borderColor: `${color}25` }}
            >
              <div className="mb-4">
                <div className="font-mono text-[10px] mb-1" style={{ color }}>
                  {subtitle}
                </div>
                <div className="font-display font-semibold text-lg">{title}</div>
              </div>
              <div className="space-y-2">
                {rows.map(([k, v]) => (
                  <div key={k} className="flex items-center justify-between py-1.5
                                         border-b border-white/5 last:border-0">
                    <span className="font-mono text-[10px] text-[#444]">{k}</span>
                    <span className="font-mono text-[10px] text-white">{v}</span>
                  </div>
                ))}
              </div>
            </motion.div>
          ))}
        </div>
      </div>
    </section>
  );
}
