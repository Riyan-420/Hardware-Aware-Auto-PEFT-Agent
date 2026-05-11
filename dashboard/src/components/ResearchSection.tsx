import { motion } from 'framer-motion';
import { BookOpen, ExternalLink } from 'lucide-react';

const PAPERS = [
  {
    title:   'LoRA: Low-Rank Adaptation of Large Language Models',
    authors: 'Hu et al., 2021',
    venue:   'arXiv:2106.09685',
    finding: 'Reduces trainable params to 0.01% of base model with no quality loss.',
    color:   '#818cf8',
    href:    'https://arxiv.org/abs/2106.09685',
  },
  {
    title:   'QLoRA: Efficient Finetuning of Quantized LLMs',
    authors: 'Dettmers et al., 2023',
    venue:   'arXiv:2305.14314',
    finding: 'NF4 4-bit quantization matches BF16 quality on 65B parameter models.',
    color:   '#38bdf8',
    href:    'https://arxiv.org/abs/2305.14314',
  },
  {
    title:   'Hardware-Aware Auto-PEFT',
    authors: 'Zhang et al., 2025',
    venue:   'arXiv:2601.21003',
    finding: 'EIpu acquisition finds Pareto-optimal PEFT configs 3x faster than grid search.',
    color:   '#34d399',
    href:    'https://arxiv.org/abs/2601.21003',
  },
  {
    title:   'Practical Bayesian Optimization of Machine Learning Algorithms',
    authors: 'Snoek, Larochelle & Adams, 2012',
    venue:   'NeurIPS 2012',
    finding: 'GP surrogate + Expected Improvement outperforms random search on HPO.',
    color:   '#f59e0b',
    href:    'https://arxiv.org/abs/1206.2944',
  },
  {
    title:   'Unsloth: 2x Faster Fine-tuning',
    authors: 'Han & Han, 2023',
    venue:   'github.com/unslothai/unsloth',
    finding: '2x throughput, 60% VRAM reduction on LoRA for LLaMA-3 and Qwen2.',
    color:   '#fb923c',
    href:    'https://github.com/unslothai/unsloth',
  },
  {
    title:   'BoTorch: A Framework for Efficient Monte-Carlo Bayesian Optimization',
    authors: 'Balandat et al., 2020',
    venue:   'NeurIPS 2020',
    finding: 'GPU-accelerated GP fits with LogEI for numerical stability.',
    color:   '#f87171',
    href:    'https://arxiv.org/abs/1910.06403',
  },
];

export default function ResearchSection() {
  return (
    <section className="py-24 border-t border-white/5">
      <div className="max-w-7xl mx-auto px-6">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="mb-12"
        >
          <div className="label mb-3">Prior Art · Hallucination Safeguards</div>
          <h2 className="font-display font-semibold tracking-tight"
              style={{ fontSize: 'clamp(28px, 4vw, 48px)' }}>
            Research Foundations
          </h2>
          <p className="text-[#555] text-sm mt-3 max-w-xl">
            Every design decision is grounded in peer-reviewed publications.
            These are the 6 core papers the agent cites in its sanity check.
          </p>
        </motion.div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {PAPERS.map(({ title, authors, venue, finding, color, href }, i) => (
            <motion.a
              key={title}
              href={href}
              target="_blank"
              rel="noreferrer"
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true }}
              transition={{ delay: i * 0.07 }}
              whileHover={{ y: -4, borderColor: `${color}50` }}
              className="glass rounded-2xl border p-5 flex flex-col gap-3 group
                         cursor-pointer transition-all duration-300 no-underline"
            >
              <div className="flex items-start justify-between gap-2">
                <BookOpen size={14} style={{ color }} className="flex-shrink-0 mt-0.5" />
                <ExternalLink size={11} className="text-[#333] group-hover:text-[#666]
                                                    transition-colors flex-shrink-0 ml-auto" />
              </div>
              <div>
                <div className="text-[11px] font-medium text-white leading-snug mb-1">{title}</div>
                <div className="font-mono text-[9px]" style={{ color }}>{venue}</div>
              </div>
              <div className="font-mono text-[9px] text-[#555] leading-relaxed border-t border-white/5 pt-2">
                {finding}
              </div>
              <div className="font-mono text-[9px] text-[#444]">{authors}</div>
            </motion.a>
          ))}
        </div>
      </div>
    </section>
  );
}
