import { motion } from 'framer-motion';
import {
  ScatterChart, Scatter, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, ReferenceLine,
} from 'recharts';
import { TrendingDown, Info } from 'lucide-react';
import type { Trial, ParetoPoint, VRAMSample } from '../types';
import {
  AreaChart, Area,
} from 'recharts';

interface Props {
  trials: Trial[];
  pareto: ParetoPoint[];
  vram:   VRAMSample[];
}

const RANK_COLOR: Record<number, string> = {
  4:   '#818cf8',
  8:   '#34d399',
  16:  '#38bdf8',
  32:  '#60a5fa',
  64:  '#a78bfa',
  128: '#f59e0b',
};
const rankColor = (r: number) => RANK_COLOR[r] ?? '#888';

function CustomDot(props: any) {
  const { cx, cy, payload } = props;
  const isPareto = payload.is_pareto;
  const color    = rankColor(payload.rank);
  const r        = isPareto ? 10 : 7;

  return (
    <g>
      {isPareto && (
        <circle cx={cx} cy={cy} r={r + 5}
          fill="none" stroke={color} strokeWidth={1} strokeOpacity={0.3} />
      )}
      <circle cx={cx} cy={cy} r={r}
        fill={color} fillOpacity={isPareto ? 1 : 0.65}
        stroke={isPareto ? '#fff' : 'none'} strokeWidth={isPareto ? 1 : 0}
      />
      {isPareto && (
        <text x={cx} y={cy - 14} textAnchor="middle" fontSize={9}
          fill="#f59e0b" fontFamily="JetBrains Mono">
          ★
        </text>
      )}
    </g>
  );
}

function CustomTooltip({ active, payload }: any) {
  if (!active || !payload?.length) return null;
  const d = payload[0].payload as Trial;
  return (
    <div className="glass border rounded-xl p-3 text-[11px] font-mono shadow-2xl">
      <div className="label mb-2">Trial {d.trial_id} {d.is_pareto ? '★ Pareto' : ''}</div>
      <div className="text-white">Rank <span className="text-accent">{d.rank}</span></div>
      <div className="text-white">Alpha <span className="text-accent">{d.alpha}</span></div>
      <div className="text-white">Perplexity <span className="text-success">{d.perplexity?.toFixed(4)}</span></div>
      <div className="text-white">VRAM <span className="text-accent">{d.peak_vram_gb?.toFixed(2)} GB</span> <span className="text-[#555]">(adapter)</span></div>
    </div>
  );
}

function VRAMChart({ vram }: { vram: VRAMSample[] }) {
  if (!vram.length) return (
    <div className="h-32 flex items-center justify-center text-[#444] text-xs font-mono">
      No VRAM history yet
    </div>
  );
  return (
    <ResponsiveContainer width="100%" height={128}>
      <AreaChart data={vram} margin={{ top: 4, right: 0, bottom: 0, left: 0 }}>
        <defs>
          <linearGradient id="vramGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%"  stopColor="#38bdf8" stopOpacity={0.3} />
            <stop offset="95%" stopColor="#38bdf8" stopOpacity={0} />
          </linearGradient>
        </defs>
        <XAxis dataKey="ts" hide />
        <YAxis domain={[0, 17]} hide />
        <CartesianGrid strokeDasharray="3 3" />
        <ReferenceLine y={15.5} stroke="#f87171" strokeDasharray="4 4" strokeWidth={1} />
        <Area type="monotone" dataKey="vram"
          stroke="#38bdf8" strokeWidth={1.5}
          fill="url(#vramGrad)" dot={false} />
      </AreaChart>
    </ResponsiveContainer>
  );
}

export default function ParetoSection({ trials, pareto, vram }: Props) {
  const paretoIds = new Set(pareto.map(p => p.trial_id));
  const scatterData = trials
    .filter(t => !t.aborted && t.perplexity < 999)
    .map(t => ({ ...t, is_pareto: paretoIds.has(t.trial_id) }));

  const ranks = [...new Set(trials.map(t => t.rank))].sort((a, b) => a - b);

  return (
    <section id="optimization" className="py-24 border-t border-white/5">
      <div className="max-w-7xl mx-auto px-6">
        {/* Heading */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="mb-12"
        >
          <div className="label mb-3">Bayesian Optimization · EIpu Acquisition</div>
          <h2 className="font-display font-semibold tracking-tight"
              style={{ fontSize: 'clamp(28px, 4vw, 48px)' }}>
            Pareto Front
            <span className="text-[#333]"> · Quality vs Memory</span>
          </h2>
          <p className="text-[#555] text-sm mt-3 max-w-2xl leading-7">
            Each dot is a LoRA fine-tuning trial — plotted by <span className="text-[#888]">adapter VRAM overhead (x-axis)</span> vs <span className="text-[#888]">perplexity (y-axis, lower = better)</span>.
            Highlighted dots with rings are <span className="text-accent">Pareto-optimal</span> — no other trial achieves both lower perplexity AND lower VRAM simultaneously.
            Color encodes LoRA rank. The tight cluster shows the optimizer converged: most trials achieved near-identical quality at the same memory cost.
          </p>
        </motion.div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Main scatter */}
          <motion.div
            initial={{ opacity: 0, x: -20 }}
            whileInView={{ opacity: 1, x: 0 }}
            viewport={{ once: true }}
            className="lg:col-span-2 glass rounded-2xl p-6 border"
          >
            {scatterData.length === 0 ? (
              <div className="h-72 flex flex-col items-center justify-center gap-3">
                <div className="w-12 h-12 rounded-full border border-white/10 flex items-center justify-center">
                  <TrendingDown size={20} className="text-[#333]" />
                </div>
                <p className="text-[#444] text-sm font-mono">
                  Awaiting trials — click Run 30 Trials
                </p>
              </div>
            ) : (
              <>
                <ResponsiveContainer width="100%" height={300}>
                  <ScatterChart margin={{ top: 16, right: 24, bottom: 16, left: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis
                      dataKey="peak_vram_gb" type="number" name="VRAM"
                      label={{ value: 'VRAM (GB)', position: 'insideBottom', offset: -4, fill: '#555', fontSize: 11 }}
                      domain={['auto', 'auto']} tickCount={5}
                    />
                    <YAxis
                      dataKey="perplexity" type="number" name="Perplexity"
                      label={{ value: 'Perplexity', angle: -90, position: 'insideLeft', fill: '#555', fontSize: 11 }}
                      domain={['auto', 'auto']}
                    />
                    <Tooltip content={<CustomTooltip />} cursor={{ fill: 'rgba(255,255,255,0.03)' }} />
                    <Scatter data={scatterData} shape={<CustomDot />} />
                  </ScatterChart>
                </ResponsiveContainer>

                {/* Legend */}
                <div className="flex flex-wrap gap-3 mt-4">
                  {ranks.map(r => (
                    <div key={r} className="flex items-center gap-1.5">
                      <div className="w-2.5 h-2.5 rounded-full" style={{ background: rankColor(r) }} />
                      <span className="font-mono text-[10px] text-[#555]">rank {r}</span>
                    </div>
                  ))}
                  <div className="flex items-center gap-1.5">
                    <span className="text-[#f59e0b] text-[10px]">★</span>
                    <span className="font-mono text-[10px] text-[#555]">Pareto optimal</span>
                  </div>
                </div>
              </>
            )}
          </motion.div>

          {/* Side panel */}
          <div className="flex flex-col gap-4">
            {/* VRAM history */}
            <motion.div
              initial={{ opacity: 0, x: 20 }}
              whileInView={{ opacity: 1, x: 0 }}
              viewport={{ once: true }}
              className="glass rounded-2xl p-5 border flex-1"
            >
              <div className="label mb-1">VRAM · Live History</div>
              <p className="text-[#444] text-[9px] font-mono mb-3 leading-relaxed">
                Live GPU memory sampled at 1 Hz via pynvml.
                Flat near 0 = GPU is idle (no training running).
                Spikes to ~8.79 GB appear during active training trials.
              </p>
              <VRAMChart vram={vram} />
              <div className="mt-2 flex items-center justify-between text-[10px] font-mono text-[#444]">
                <span>0 GB</span>
                <span className="text-danger">— 15.5 GB ceiling</span>
                <span>17.1 GB total</span>
              </div>
              <div className="mt-2 flex items-start gap-1.5">
                <Info size={9} className="text-[#333] mt-0.5 flex-shrink-0" />
                <span className="text-[9px] font-mono text-[#333]">
                  Peak during training: <span className="text-accent">8.79 GB</span> (51% utilization)
                </span>
              </div>
            </motion.div>

            {/* Best configs */}
            <motion.div
              initial={{ opacity: 0, x: 20 }}
              whileInView={{ opacity: 1, x: 0 }}
              viewport={{ once: true }}
              transition={{ delay: 0.1 }}
              className="glass rounded-2xl p-5 border"
            >
              <div className="label mb-3">Pareto-Optimal Configs</div>
              {pareto.length === 0 ? (
                <p className="text-[#444] text-xs font-mono">No data yet</p>
              ) : (
                <div className="space-y-2">
                  {pareto.slice(0, 4).map((p) => (
                    <div key={p.trial_id} className="flex items-center justify-between py-2
                                                     border-b border-white/5 last:border-0">
                      <div>
                        <span className="font-mono text-[10px] text-[#555]">T{p.trial_id} · </span>
                        <span className="font-mono text-[10px] text-accent">r{p.rank} α{p.alpha}</span>
                      </div>
                      <div className="text-right">
                        <div className="font-mono text-xs text-success">{p.perplexity.toFixed(4)}</div>
                        <div className="font-mono text-[9px] text-[#444]">{p.vram_gb.toFixed(2)} GB</div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </motion.div>
          </div>
        </div>
      </div>
    </section>
  );
}
