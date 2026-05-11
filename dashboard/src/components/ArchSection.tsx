import { motion } from 'framer-motion';
import { useInView } from 'framer-motion';
import { useRef } from 'react';

interface BoxProps {
  x: number; y: number; w: number; h: number;
  label: string; sub: string;
  color: string; delay?: number; active?: boolean;
}

function ArchBox({ x, y, w, h, label, sub, color, delay = 0, active }: BoxProps) {
  const ref = useRef(null);
  const inView = useInView(ref, { once: true });

  return (
    <motion.g ref={ref}>
      <motion.rect
        x={x} y={y} width={w} height={h} rx={6}
        fill={`${color}12`}
        stroke={color}
        strokeWidth={active ? 1.5 : 1}
        strokeOpacity={0.5}
        initial={{ opacity: 0, scale: 0.9 }}
        animate={inView ? { opacity: 1, scale: 1 } : {}}
        transition={{ delay, duration: 0.5, ease: [0.16, 1, 0.3, 1] }}
        style={{ transformOrigin: `${x + w / 2}px ${y + h / 2}px` }}
      />
      {active && (
        <motion.rect
          x={x} y={y} width={w} height={h} rx={6}
          fill="none"
          stroke={color}
          strokeWidth={2}
          strokeOpacity={0}
          animate={{ strokeOpacity: [0, 0.6, 0] }}
          transition={{ repeat: Infinity, duration: 2, delay }}
        />
      )}
      <motion.text
        x={x + w / 2} y={y + h / 2 - 7}
        textAnchor="middle"
        fill="white"
        fontSize={11}
        fontFamily="Space Grotesk, sans-serif"
        fontWeight={600}
        initial={{ opacity: 0 }}
        animate={inView ? { opacity: 1 } : {}}
        transition={{ delay: delay + 0.2 }}
      >
        {label}
      </motion.text>
      <motion.text
        x={x + w / 2} y={y + h / 2 + 9}
        textAnchor="middle"
        fill={color}
        fontSize={8.5}
        fontFamily="JetBrains Mono, monospace"
        initial={{ opacity: 0 }}
        animate={inView ? { opacity: 0.8 } : {}}
        transition={{ delay: delay + 0.3 }}
      >
        {sub}
      </motion.text>
    </motion.g>
  );
}

interface ArrowProps {
  path: string; color: string; delay?: number; label?: string;
  lx?: number; ly?: number;
}

function AnimArrow({ path, color, delay = 0, label, lx, ly }: ArrowProps) {
  const ref = useRef(null);
  const inView = useInView(ref, { once: true });

  const id = `arr-${path.slice(1, 8).replace(/\s/g, '')}`;

  return (
    <motion.g ref={ref}>
      <defs>
        <marker id={id} markerWidth={6} markerHeight={6} refX={5} refY={3} orient="auto">
          <path d="M0,0 L0,6 L6,3 z" fill={color} fillOpacity={0.7} />
        </marker>
      </defs>
      <motion.path
        d={path}
        fill="none"
        stroke={color}
        strokeWidth={1.5}
        strokeOpacity={0.6}
        markerEnd={`url(#${id})`}
        pathLength={1}
        initial={{ pathLength: 0, opacity: 0 }}
        animate={inView ? { pathLength: 1, opacity: 1 } : {}}
        transition={{ delay, duration: 0.9, ease: 'easeInOut' }}
      />
      {label && lx != null && ly != null && (
        <motion.text
          x={lx} y={ly}
          textAnchor="middle"
          fill={color}
          fontSize={8}
          fontFamily="JetBrains Mono, monospace"
          fillOpacity={0.7}
          initial={{ opacity: 0 }}
          animate={inView ? { opacity: 1 } : {}}
          transition={{ delay: delay + 0.6 }}
        >
          {label}
        </motion.text>
      )}
    </motion.g>
  );
}

export default function ArchSection() {
  const svgW = 780, svgH = 360;

  return (
    <section id="architecture" className="py-24 border-t border-white/5">
      <div className="max-w-7xl mx-auto px-6">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="mb-12"
        >
          <div className="label mb-3">System Design · Agent Architecture</div>
          <h2 className="font-display font-semibold tracking-tight"
              style={{ fontSize: 'clamp(28px, 4vw, 48px)' }}>
            AutoPEFT Agent
            <span className="text-[#333]"> Pipeline</span>
          </h2>
          <p className="text-[#555] text-sm mt-3 max-w-xl">
            The optimizer asks for a config, trains Qwen2.5-7B with LoRA adapters, captures
            the loss curve and VRAM, then tells the surrogate + GP the observation.
          </p>
        </motion.div>

        <motion.div
          initial={{ opacity: 0 }}
          whileInView={{ opacity: 1 }}
          viewport={{ once: true }}
          className="glass rounded-2xl border overflow-hidden p-4"
        >
          <svg
            viewBox={`0 0 ${svgW} ${svgH}`}
            width="100%"
            style={{ maxHeight: 380 }}
          >
            {/* Row 1 */}
            <ArchBox x={20}  y={40}  w={130} h={56} label="Config Space" sub="rank·alpha·dropout"  color="#818cf8" delay={0} />
            <ArchBox x={200} y={40}  w={150} h={56} label="Bayesian Optimizer" sub="GP + EIpu acq." color="#38bdf8" delay={0.1} active />
            <ArchBox x={410} y={40}  w={130} h={56} label="PEFTConfig"   sub="LoRA hyperparams"    color="#34d399" delay={0.2} />
            <ArchBox x={590} y={40}  w={160} h={56} label="Unsloth Trainer" sub="4-bit NF4 · QLoRA" color="#f59e0b" delay={0.3} active />

            {/* Row 2 */}
            <ArchBox x={590} y={170} w={160} h={56} label="Loss Curve"   sub="50 CE-loss steps"    color="#fb923c" delay={0.5} />
            <ArchBox x={410} y={170} w={130} h={56} label="AutoPEFT Surrogate" sub="MLP + GRU"     color="#a78bfa" delay={0.6} />
            <ArchBox x={200} y={170} w={150} h={56} label="Observation Buffer" sub="(X, pplx, vram)" color="#38bdf8" delay={0.7} />
            <ArchBox x={20}  y={170} w={130} h={56} label="Pareto Front" sub="min pplx + min VRAM" color="#f59e0b" delay={0.8} />

            {/* Row 3 — Telemetry */}
            <ArchBox x={410} y={295} w={130} h={50} label="Telemetry Monitor" sub="pynvml · CSV"   color="#f87171" delay={0.9} />

            {/* Arrows row 1 */}
            <AnimArrow path="M150,68 L197,68"    color="#818cf8" delay={0.15} label="encode" lx={173} ly={62} />
            <AnimArrow path="M350,68 L407,68"    color="#38bdf8" delay={0.25} label="ask()"  lx={378} ly={62} />
            <AnimArrow path="M540,68 L587,68"    color="#34d399" delay={0.35} label="train"  lx={563} ly={62} />

            {/* Trainer down to loss */}
            <AnimArrow path="M670,96 L670,167"   color="#f59e0b" delay={0.45} label="curve" lx={686} ly={136} />

            {/* Loss back to surrogate */}
            <AnimArrow path="M590,198 L543,198"  color="#a78bfa" delay={0.55} label="update" lx={566} ly={192} />

            {/* Surrogate to buffer */}
            <AnimArrow path="M410,198 L353,198"  color="#38bdf8" delay={0.65} />

            {/* Buffer to optimizer feedback */}
            <AnimArrow path="M275,170 L275,96"   color="#38bdf8" delay={0.75} label="tell()" lx={256} ly={134} />

            {/* Buffer to pareto */}
            <AnimArrow path="M200,198 L153,198"  color="#f59e0b" delay={0.85} />

            {/* Telemetry up to trainer */}
            <AnimArrow path="M475,295 L475,170 " color="#f87171" delay={0.95} label="VRAM" lx={492} ly={236} />

            {/* Pareto back to BO */}
            <AnimArrow
              path="M85,170 Q85,280 600,320 Q700,330 685,98"
              color="#f59e0b" delay={1.1} label="Pareto-aware" lx={400} ly={340}
            />

            {/* Labels */}
            <text x={390} y={350} textAnchor="middle" fontSize={9} fontFamily="JetBrains Mono"
              fill="#333">Feedback loop · 30 trials</text>
          </svg>
        </motion.div>

        {/* Legend */}
        <div className="mt-6 flex flex-wrap gap-5">
          {[
            { color: '#38bdf8', label: 'Core Loop' },
            { color: '#f59e0b', label: 'Training / Results' },
            { color: '#a78bfa', label: 'Surrogate Network' },
            { color: '#f87171', label: 'VRAM Telemetry' },
            { color: '#818cf8', label: 'Search Space' },
          ].map(({ color, label }) => (
            <div key={label} className="flex items-center gap-2">
              <div className="w-3 h-0.5 rounded" style={{ background: color }} />
              <span className="font-mono text-[10px] text-[#555]">{label}</span>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
