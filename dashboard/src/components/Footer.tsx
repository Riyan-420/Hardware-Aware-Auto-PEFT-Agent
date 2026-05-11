import { Cpu } from 'lucide-react';

const STACK = [
  'Qwen2.5-7B', 'Unsloth', 'BoTorch', 'bitsandbytes',
  'PyTorch 2.11+cu128', 'FastAPI', 'React 18', 'Framer Motion',
  'Recharts', 'Tailwind CSS', 'TypeScript',
];

export default function Footer() {
  return (
    <footer className="border-t border-white/5 py-16">
      <div className="max-w-7xl mx-auto px-6">
        <div className="divider mb-12" />
        <div className="flex flex-col md:flex-row items-start justify-between gap-8 mb-10">
          {/* Brand */}
          <div>
            <div className="flex items-center gap-2.5 mb-3">
              <Cpu size={18} className="text-accent" />
              <span className="font-display font-semibold text-sm">
                AUTO<span className="text-accent">PEFT</span> Agent
              </span>
            </div>
            <p className="text-[#444] text-xs max-w-xs leading-relaxed">
              Autonomous Hardware-Aware LLM Optimization via Bayesian Search.
              Built for NVIDIA RTX 5080 + Intel Core Ultra 9.
            </p>
          </div>

          {/* Links */}
          <div className="flex gap-12">
            <div>
              <div className="label mb-3">Project</div>
              <div className="space-y-2 text-[12px] text-[#555]">
                <div><a href="#optimization" className="hover:text-white transition-colors">Pareto Front</a></div>
                <div><a href="#trials" className="hover:text-white transition-colors">Trial History</a></div>
                <div><a href="#architecture" className="hover:text-white transition-colors">Architecture</a></div>
              </div>
            </div>
            <div>
              <div className="label mb-3">Research</div>
              <div className="space-y-2 text-[12px] text-[#555]">
                <div><a href="https://arxiv.org/abs/2106.09685" target="_blank" rel="noreferrer"
                  className="hover:text-white transition-colors">LoRA Paper</a></div>
                <div><a href="https://arxiv.org/abs/2305.14314" target="_blank" rel="noreferrer"
                  className="hover:text-white transition-colors">QLoRA Paper</a></div>
                <div><a href="https://arxiv.org/abs/2601.21003" target="_blank" rel="noreferrer"
                  className="hover:text-white transition-colors">Auto-PEFT Paper</a></div>
              </div>
            </div>
          </div>
        </div>

        {/* Tech stack badges */}
        <div className="flex flex-wrap gap-2 mb-8">
          {STACK.map(s => (
            <span key={s} className="px-2 py-0.5 rounded font-mono text-[9px] text-[#444]
                                     border border-white/6 bg-white/2">
              {s}
            </span>
          ))}
        </div>

        <div className="divider mb-6" />

        <div className="flex items-center justify-between text-[10px] font-mono text-[#333]">
          <span>Hardware-Aware Auto-PEFT Agent · Bayesian Hyperparameter Optimization for LLMs</span>
          <span>RTX 5080 · NVIDIA Blackwell sm_120 · CUDA 12.8</span>
        </div>
      </div>
    </footer>
  );
}
