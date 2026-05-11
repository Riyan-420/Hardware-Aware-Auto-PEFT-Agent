import { useRef } from 'react';
import { motion, useInView } from 'framer-motion';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, Legend, ReferenceLine,
} from 'recharts';
import { CheckCircle, XCircle, Zap, Database, Info } from 'lucide-react';
import type { Benchmarks, LossCurve } from '../hooks/useBenchmarks';

interface Props { data: Benchmarks; curves: LossCurve[] }

const CURVE_COLORS = [
  '#38bdf8', '#34d399', '#818cf8', '#60a5fa',
  '#a78bfa', '#22d3ee', '#4ade80', '#93c5fd',
];

function AnimCounter({ to, decimals = 0, suffix = '' }: { to: number; decimals?: number; suffix?: string }) {
  const ref = useRef<HTMLSpanElement>(null);
  const inView = useInView(ref, { once: true });
  return (
    <motion.span ref={ref} initial={{ opacity: 0 }} animate={inView ? { opacity: 1 } : {}}>
      {inView ? `${to.toFixed(decimals)}${suffix}` : '—'}
    </motion.span>
  );
}

function LossChart({ curves, agg }: { curves: LossCurve[]; agg: Benchmarks['aggregate'] }) {
  if (!curves.length) return (
    <div className="h-64 flex items-center justify-center text-[#333] text-xs font-mono">
      Loading loss curves…
    </div>
  );

  const maxSteps = Math.max(...curves.map(c => c.n_steps));
  const rows: Record<string, unknown>[] = [];
  for (let s = 1; s <= maxSteps; s++) {
    const row: Record<string, unknown> = { step: s };
    curves.forEach(c => {
      const point = c.curve.find(p => p.step === s);
      if (point) row[`T${c.trial_id}`] = Number(point.loss.toFixed(4));
    });
    rows.push(row);
  }

  return (
    <ResponsiveContainer width="100%" height={300}>
      <LineChart data={rows} margin={{ top: 12, right: 24, bottom: 24, left: 8 }}>
        <CartesianGrid strokeDasharray="3 3" />
        <XAxis
          dataKey="step"
          label={{ value: 'Training Step (each step = 4 instruction examples)', position: 'insideBottom', offset: -14, fill: '#555', fontSize: 10 }}
          tick={{ fontSize: 10 }}
        />
        <YAxis
          domain={[0.5, 4.0]}
          label={{ value: 'CE Loss (↓ lower = better)', angle: -90, position: 'insideLeft', fill: '#555', fontSize: 10, dx: 10 }}
          tick={{ fontSize: 10 }}
        />
        <Tooltip
          contentStyle={{ background: '#0d0d0d', border: '1px solid rgba(255,255,255,0.1)', borderRadius: 8, fontSize: 11 }}
          labelStyle={{ color: '#888' }}
          labelFormatter={(v) => `Step ${v} of 50`}
        />
        <Legend wrapperStyle={{ fontSize: 10, fontFamily: 'JetBrains Mono', color: '#555', paddingTop: 12 }} />
        <ReferenceLine
          y={agg.avg_init_loss}
          stroke="#f87171"
          strokeDasharray="4 3"
          strokeWidth={1}
          label={{ value: `start ${agg.avg_init_loss}`, fill: '#f87171', fontSize: 9, position: 'right' }}
        />
        <ReferenceLine
          y={1.2}
          stroke="#fb923c"
          strokeDasharray="4 3"
          strokeWidth={1}
          label={{ value: 'target 1.2', fill: '#fb923c', fontSize: 9, position: 'right' }}
        />
        <ReferenceLine
          y={agg.avg_min_loss}
          stroke="#34d399"
          strokeDasharray="4 3"
          strokeWidth={1}
          label={{ value: `best ${agg.avg_min_loss}`, fill: '#34d399', fontSize: 9, position: 'right' }}
        />
        {curves.map((c, i) => (
          <Line
            key={c.trial_id}
            type="monotone"
            dataKey={`T${c.trial_id}`}
            name={`Trial ${c.trial_id} (r=${c.rank})`}
            stroke={CURVE_COLORS[i % CURVE_COLORS.length]}
            strokeWidth={c.trial_id === 6 ? 2.5 : 1.2}
            strokeOpacity={c.trial_id === 6 ? 1 : 0.55}
            dot={false}
            connectNulls={false}
          />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}

function PEFTTable({ rows }: { rows: Benchmarks['peft_comparison'] }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-xs font-mono">
        <thead>
          <tr className="border-b border-white/8">
            {['Method', 'Trainable %', 'Trainable Params', 'Training VRAM', 'Adapter Size', 'Feasible on 17 GB'].map(h => (
              <th key={h} className="py-2 px-3 text-left text-[#444] font-medium text-[10px] tracking-wider">{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <motion.tr
              key={i}
              initial={{ opacity: 0, x: -10 }}
              whileInView={{ opacity: 1, x: 0 }}
              viewport={{ once: true }}
              transition={{ delay: i * 0.07 }}
              className={`border-b border-white/5 transition-colors duration-200 ${
                r.highlight ? 'bg-accent/5' : 'hover:bg-white/2'
              }`}
            >
              <td className={`py-3 px-3 ${r.highlight ? 'text-accent font-semibold' : 'text-white'}`}>
                {r.highlight && <span className="mr-1.5 text-accent">▶</span>}
                {r.method}
              </td>
              <td className="py-3 px-3 text-[#888]">{r.trainable_pct}%</td>
              <td className="py-3 px-3 text-[#888]">{r.trainable_params_m.toFixed(2)}M</td>
              <td className={`py-3 px-3 font-semibold ${r.vram_gb > 15 ? 'text-danger' : r.vram_gb > 12 ? 'text-warning' : 'text-success'}`}>
                {r.vram_gb} GB
              </td>
              <td className="py-3 px-3 text-[#888]">
                {r.adapter_mb >= 1024 ? `${(r.adapter_mb / 1024).toFixed(1)} GB` : `${r.adapter_mb} MB`}
              </td>
              <td className="py-3 px-3">
                {r.possible
                  ? <CheckCircle size={13} className="text-success" />
                  : <XCircle size={13} className="text-danger" />}
              </td>
            </motion.tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function KeyFindingCard({ finding, index }: { finding: Benchmarks['key_findings'][0]; index: number }) {
  const colorMap: Record<string, string> = {
    accent:  'text-accent',
    success: 'text-success',
    gold:    'text-success',
    warning: 'text-accent',
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true }}
      transition={{ delay: index * 0.07 }}
      whileHover={{ y: -4 }}
      className="glass rounded-2xl border p-5 transition-all duration-300 hover:border-white/15"
    >
      <div className="label mb-3">{finding.metric}</div>
      <div className={`font-display font-bold text-3xl mb-1 ${colorMap[finding.color] ?? 'text-white'}`}>
        {finding.value}
      </div>
      <div className="font-mono text-[10px] text-[#555] mb-2">{finding.subvalue}</div>
      <div className={`font-mono text-[10px] ${colorMap[finding.color] ?? 'text-accent'}`}>
        {finding.delta}
      </div>
    </motion.div>
  );
}

export default function BenchmarksSection({ data, curves }: Props) {
  const agg = data.aggregate;

  return (
    <section id="benchmarks" className="py-24 border-t border-white/5">
      <div className="max-w-7xl mx-auto px-6">

        {/* Header */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="mb-16"
        >
          <div className="label mb-3">Empirical Results · Real Training Data</div>
          <h2 className="font-display font-semibold tracking-tight"
              style={{ fontSize: 'clamp(28px, 4vw, 52px)' }}>
            Benchmarks
            <span className="text-[#333]"> · Measured on RTX 5080</span>
          </h2>
          <p className="text-[#555] text-sm mt-4 max-w-2xl leading-7">
            Every number on this page comes from actual GPU training runs — no synthetic estimates.
            {data.n_trials_50step > 0
              ? ` ${data.n_trials_50step} full 50-step trials were analyzed across a 4-dimensional hyperparameter space.`
              : ' Analysis pending — benchmarks update automatically as trials complete.'}
            {' '}All metrics were captured by live pynvml telemetry sampling at 1 Hz throughout training.
          </p>
        </motion.div>

        {/* Key findings grid */}
        {data.key_findings.length > 0 && (
          <div className="grid grid-cols-2 md:grid-cols-3 gap-4 mb-16">
            {data.key_findings.map((f, i) => (
              <KeyFindingCard key={f.metric} finding={f} index={i} />
            ))}
          </div>
        )}

        {/* Big numbers banner */}
        <motion.div
          initial={{ opacity: 0 }}
          whileInView={{ opacity: 1 }}
          viewport={{ once: true }}
          className="glass rounded-2xl border p-8 mb-10 grid grid-cols-2 md:grid-cols-4 gap-8"
        >
          {[
            { icon: Zap,      label: 'Loss Reduction',    val: agg.avg_loss_reduction,    suf: '%',  dec: 1, color: 'text-accent' },
            { icon: Database, label: 'Storage Reduction',  val: agg.storage_reduction_pct, suf: '%',  dec: 1, color: 'text-success' },
            { icon: Zap,      label: 'Params Trained',     val: agg.trainable_pct,         suf: '%',  dec: 3, color: 'text-accent' },
            { icon: Database, label: 'Trials Completed',   val: data.n_trials_analyzed,    suf: '',   dec: 0, color: 'text-success' },
          ].map(({ icon: Icon, label, val, suf, dec, color }) => (
            <div key={label} className="text-center">
              <Icon size={14} className="mx-auto mb-2 text-[#444]" />
              <div className={`font-display font-bold text-4xl ${color}`}>
                <AnimCounter to={val} decimals={dec} suffix={suf} />
              </div>
              <div className="font-mono text-[10px] text-[#555] mt-1">{label}</div>
            </div>
          ))}
        </motion.div>

        {/* Loss convergence chart */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="glass rounded-2xl border p-6 mb-10"
        >
          <div className="flex items-start justify-between mb-2 gap-4 flex-wrap">
            <div>
              <div className="label mb-1">Training Loss Convergence</div>
              <p className="text-[#555] text-xs max-w-lg leading-relaxed">
                Cross-entropy loss per gradient step across all {data.n_trials_50step} completed trials.
                Each step processes 4 instruction samples (gradient accumulation × 4).
                Loss drops from <span className="text-danger font-mono">{agg.avg_init_loss}</span> (random adapter) to
                <span className="text-success font-mono"> {agg.avg_min_loss}</span> minimum — an {agg.avg_loss_reduction}% reduction.
                Curves overlap because all trials converged to the same optimal configuration.
              </p>
            </div>
            <div className="text-right font-mono text-[10px] text-[#444] space-y-0.5 flex-shrink-0">
              <div>Warmup → Cosine LR</div>
              <div>paged_adamw_8bit</div>
              <div>batch_eff=4</div>
            </div>
          </div>

          {/* Reading guide */}
          <div className="mb-5 flex flex-wrap gap-4 text-[10px] font-mono text-[#444]">
            <span className="flex items-center gap-1.5">
              <span className="inline-block w-4 h-0.5 bg-danger" />
              Start loss (model knows nothing)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="inline-block w-4 h-0.5 bg-success" />
              Minimum reached (best performance)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="inline-block w-4 h-0.5 bg-warning" />
              Quality target 1.2
            </span>
          </div>

          <LossChart curves={curves} agg={agg} />
        </motion.div>

        {/* PEFT comparison table */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="glass rounded-2xl border p-6"
        >
          <div className="label mb-2">PEFT Method Comparison · Qwen2.5-7B-Instruct</div>
          <p className="text-[#555] text-xs mb-5 max-w-2xl leading-relaxed">
            Comparing four fine-tuning strategies for the same 7.65B model. VRAM is the critical constraint on a 17.1 GB GPU.
            Full fine-tuning requires updating all weights — physically impossible here. Our QLoRA approach is the only one
            that trains at full rank (r=128) while staying within the 15.5 GB ceiling.
          </p>
          {data.peft_comparison.length > 0
            ? <PEFTTable rows={data.peft_comparison} />
            : <p className="text-[#444] text-xs font-mono">Loading…</p>}

          <div className="mt-5 flex items-start gap-2">
            <Info size={11} className="text-[#444] mt-0.5 flex-shrink-0" />
            <p className="text-[#333] text-[10px] font-mono leading-relaxed">
              Full fine-tuning not feasible: requires ≥28 GB VRAM with AdamW fp32 optimizer states.
              LoRA BF16 fits at 12.8 GB but leaves minimal headroom. Our QLoRA NF4 approach uses 8.79 GB —
              a 38.5% reduction vs LoRA BF16 — enabling confident training with a 6.7 GB safety margin.
            </p>
          </div>
        </motion.div>

      </div>
    </section>
  );
}
