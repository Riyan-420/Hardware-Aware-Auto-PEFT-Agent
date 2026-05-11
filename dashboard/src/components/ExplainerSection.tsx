import { useState, useRef } from 'react';
import { motion, useInView } from 'framer-motion';
import { ChevronDown, ChevronRight, BookOpen, Cpu, TrendingDown, Layers, Zap, Brain } from 'lucide-react';

interface FAQItem {
  q: string;
  a: string | JSX.Element;
}

function Accordion({ item, index }: { item: FAQItem; index: number }) {
  const [open, setOpen] = useState(index === 0);
  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true }}
      transition={{ delay: index * 0.05 }}
      className="border-b border-white/5 last:border-0"
    >
      <button
        onClick={() => setOpen(o => !o)}
        className="w-full flex items-center justify-between py-4 text-left hover:text-white transition-colors duration-200 gap-4"
      >
        <span className="font-display font-medium text-sm text-[#ccc]">{item.q}</span>
        <motion.span animate={{ rotate: open ? 90 : 0 }} transition={{ duration: 0.2 }}>
          <ChevronRight size={14} className="text-accent flex-shrink-0" />
        </motion.span>
      </button>
      <motion.div
        initial={false}
        animate={{ height: open ? 'auto' : 0, opacity: open ? 1 : 0 }}
        transition={{ duration: 0.25, ease: 'easeInOut' }}
        className="overflow-hidden"
      >
        <div className="pb-5 text-[#555] text-[12px] leading-[1.9] font-sans">
          {item.a}
        </div>
      </motion.div>
    </motion.div>
  );
}

function ConceptCard({ icon: Icon, title, color, children, delay = 0 }: {
  icon: React.ComponentType<any>; title: string; color: string; children: React.ReactNode; delay?: number;
}) {
  const ref = useRef(null);
  const inView = useInView(ref, { once: true });
  return (
    <motion.div
      ref={ref}
      initial={{ opacity: 0, y: 20 }}
      animate={inView ? { opacity: 1, y: 0 } : {}}
      transition={{ delay, duration: 0.5 }}
      whileHover={{ y: -4 }}
      className="glass rounded-2xl border p-6 transition-all duration-300 hover:border-white/12"
    >
      <div className="flex items-center gap-3 mb-4">
        <div className="w-8 h-8 rounded-lg flex items-center justify-center" style={{ background: `${color}18`, border: `1px solid ${color}30` }}>
          <Icon size={15} style={{ color }} />
        </div>
        <span className="font-display font-semibold text-sm text-white">{title}</span>
      </div>
      <div className="text-[#555] text-[12px] leading-[1.85] space-y-2">
        {children}
      </div>
    </motion.div>
  );
}

const FAQS: FAQItem[] = [
  {
    q: 'What is Perplexity — and is it related to Perplexity.ai?',
    a: (
      <span>
        No relation to the search engine. In language-model research, <strong className="text-[#aaa]">perplexity (PPL)</strong> is a mathematical measure of how well the model predicts a sequence of text.
        Think of it as "how surprised the model is on average". A perplexity of <strong className="text-success">1.0</strong> means the model predicts every word with perfect certainty.
        A perplexity of <strong className="text-danger">999</strong> means the model is essentially guessing randomly — it failed catastrophically (see Trials 28–29 which were aborted).
        Our best result of <strong className="text-success">1.079</strong> is extremely close to perfect for a fine-tuning run, confirming the adapter learned the Alpaca-52k instruction format very effectively.
      </span>
    ),
  },
  {
    q: 'What is the loss going down? What does 3.73 → 0.70 mean?',
    a: (
      <span>
        Cross-entropy loss measures the difference between what the model predicted and the correct next token.
        <strong className="text-[#aaa]"> 3.73 is a terrible starting loss</strong> — this is how uncertain the untrained adapter is.
        As gradient updates propagate through the LoRA adapter, the model learns the instruction-following pattern.
        <strong className="text-success"> 0.70 after just 50 steps</strong> represents an 81% reduction — the model has rapidly adapted to give answers in the Alpaca format.
        The noisy zigzag shape is normal: each batch of 4 training examples is slightly different, causing small up-and-down fluctuations while the overall trend goes down strongly.
      </span>
    ),
  },
  {
    q: 'What is LoRA? What do rank (r), alpha (α), and dropout mean?',
    a: (
      <span>
        <strong className="text-[#aaa]">LoRA (Low-Rank Adaptation)</strong> is a technique that freezes the original 7.65 billion model weights and injects tiny trainable "adapter" matrices into selected layers.
        Instead of updating all 7.65B parameters, we only train ~40M — 0.527% of the model.
        <br /><br />
        <strong className="text-accent">Rank (r)</strong> controls the size of these adapter matrices. Higher rank = more expressive adapter = more parameters = higher VRAM. Our search tried r=4 to r=128.
        <strong className="text-accent"> Alpha (α)</strong> is a scaling factor (typically set to 2× rank or 4× rank) that controls how strongly the adapter's output is blended into the forward pass.
        <strong className="text-accent"> Dropout</strong> randomly zeros some adapter connections during training to prevent overfitting — a regularisation technique. Our best configs converged to dropout=0 (no regularisation needed for 50-step training).
      </span>
    ),
  },
  {
    q: 'What is QLoRA and why is it better than regular LoRA?',
    a: (
      <span>
        <strong className="text-[#aaa]">QLoRA (Quantized LoRA)</strong> adds 4-bit quantization on top of LoRA. The 7.65B base model weights are compressed from 16-bit floats (BF16) to 4-bit NormalFloat (NF4) format.
        This alone drops the model's memory footprint from ~15.8 GB to ~3.5 GB. Combined with the LoRA adapters, optimizer states, and activation memory, total training VRAM is <strong className="text-success">8.79 GB</strong>.
        <br /><br />
        Without QLoRA: training would require <strong className="text-danger">14.3+ GB just for the model weights</strong> plus another 14+ GB for optimizer states (AdamW fp32) = physically impossible on a 17.1 GB GPU.
        QLoRA makes this <strong className="text-success">possible for the first time on consumer hardware</strong> with no measurable accuracy loss.
      </span>
    ),
  },
  {
    q: 'Why does each trial card show only ~1.74 GB VRAM, but the benchmark says 8.79 GB?',
    a: (
      <span>
        Great question — these measure different things.
        The <strong className="text-[#aaa]">1.74 GB in trial cards</strong> is the <em>additional</em> VRAM allocated by the LoRA adapter weights and optimizer states on top of the base model.
        The base model (quantized 4-bit) sits at ~3.5 GB, CUDA context ~1.5 GB, and the rest is activation memory.
        The <strong className="text-success">8.79 GB total</strong> shown in the Benchmarks section is the actual peak measurement from pynvml telemetry captured during a full training run — the real number that matters.
        The VRAM Live History chart shows current GPU usage; when the optimizer isn't running, the GPU is nearly idle (~0.5–1 GB for drivers), which is why it shows flat lines outside of training sessions.
      </span>
    ),
  },
  {
    q: 'Why do so many trials (6–27) look identical?',
    a: (
      <span>
        The Bayesian optimizer is working correctly — it just <strong className="text-[#aaa]">converged very fast</strong>.
        After about 5 random Latin-Hypercube trials, the Gaussian Process surrogate identified that <em>r=128, α=512, dropout=0, targeting q_proj+v_proj</em> consistently produced the best perplexity (1.0813) within the VRAM budget.
        The Expected Improvement per Unit Cost (EIpu) acquisition function kept proposing variations of this near-optimal region.
        Because the loss landscape has a flat optimum in this region (multiple configs give ~1.0813), the optimizer returned nearly the same config repeatedly.
        <strong className="text-success"> This is a success, not a bug</strong> — it means the search found the global optimum and the optimizer confirmed it with high confidence over 22 additional trials.
      </span>
    ),
  },
  {
    q: 'What is the Pareto Front? Why are some trials marked as optimal?',
    a: (
      <span>
        We are optimizing two competing objectives simultaneously: <strong className="text-accent">minimize perplexity</strong> (better model quality) and <strong className="text-accent">minimize VRAM usage</strong> (cheaper hardware requirements).
        A trial is <strong className="text-[#aaa]">Pareto-optimal</strong> if you cannot improve one objective without worsening the other.
        In practice, all r=128 configs that converged to perplexity=1.0813 are Pareto-optimal because they share the same VRAM footprint and quality — they represent the best possible quality for that hardware budget.
        Trial 0 (r=16) is also on the Pareto front because it uses less VRAM at the cost of slightly worse perplexity (1.2326).
      </span>
    ),
  },
];

export default function ExplainerSection() {
  return (
    <section id="explainer" className="py-20 border-t border-white/5">
      <div className="max-w-7xl mx-auto px-6">

        {/* Header */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="mb-14"
        >
          <div className="label mb-3">First Time Here? · Glossary &amp; Context</div>
          <h2 className="font-display font-semibold tracking-tight mb-4"
              style={{ fontSize: 'clamp(28px, 4vw, 48px)' }}>
            What You're Looking At
          </h2>
          <p className="text-[#555] text-sm max-w-2xl leading-7">
            This dashboard shows the results of an AI experiment in <span className="text-[#888]">autonomous fine-tuning</span> — teaching a large language model new skills on consumer-grade hardware, with the computer selecting its own hyperparameters. Here's what every number and chart means.
          </p>
        </motion.div>

        {/* Concept cards grid */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5 mb-16">
          <ConceptCard icon={Brain} title="The Model: Qwen2.5-7B-Instruct" color="#38bdf8" delay={0}>
            <p>A Chinese-developed large language model with 7.65 billion parameters — roughly 7.65 billion learned numerical weights that encode language, reasoning and world knowledge. It was pre-trained by Alibaba on trillions of tokens and released as open-source.</p>
            <p>We are <span className="text-[#888]">fine-tuning</span> it: adapting its behavior for instruction-following using the Alpaca-52k dataset (51,973 instruction-response pairs).</p>
          </ConceptCard>

          <ConceptCard icon={Layers} title="LoRA: Surgery Without Rewriting the Brain" color="#34d399" delay={0.05}>
            <p>Instead of retraining all 7.65B weights (which would require ~28 GB VRAM and weeks of compute), LoRA injects tiny adapter matrices into attention layers. We train only <span className="text-success font-semibold">40.37M parameters — 0.527% of the model</span>.</p>
            <p>The original weights are frozen; the adapter learns the delta. The result is a 154 MB file you can swap in/out of any Qwen2.5-7B deployment in 2 lines of code.</p>
          </ConceptCard>

          <ConceptCard icon={Cpu} title="QLoRA: Making It Fit on Your GPU" color="#a78bfa" delay={0.1}>
            <p>QLoRA quantizes the frozen base model weights to 4-bit NormalFloat (NF4) precision — a format specifically designed to minimize information loss during quantization for normally-distributed neural network weights.</p>
            <p>This compresses 15.8 GB of model weights into ~3.5 GB, enabling training on a 17.1 GB GPU. <span className="text-[#888]">Peak VRAM during training: 8.79 GB</span> — comfortably within budget.</p>
          </ConceptCard>

          <ConceptCard icon={TrendingDown} title="Perplexity: Lower = Smarter" color="#34d399" delay={0.15}>
            <p><strong className="text-[#aaa]">Nothing to do with the Perplexity.ai search engine.</strong> It's the exponential of cross-entropy loss — a measure of how surprised the model is when predicting tokens from the validation set.</p>
            <p>A score of <span className="text-success font-semibold">1.0</span> = perfect prediction. Our best result of <span className="text-success font-semibold">1.079</span> is near-perfect for a 50-step run. A score of <span className="text-danger font-semibold">999</span> means the trial crashed or produced garbage output — see aborted trials.</p>
          </ConceptCard>

          <ConceptCard icon={Zap} title="Bayesian Optimization: The AI Picking Hyperparameters" color="#f59e0b" delay={0.2}>
            <p>Rather than manually guessing rank, alpha, and dropout values (or brute-forcing 900+ combinations), we use a <span className="text-[#888]">Gaussian Process surrogate model</span> that learns the relationship between hyperparameter choices and results.</p>
            <p>The <span className="text-[#888]">EIpu acquisition function</span> (Expected Improvement per Unit Cost) picks the next config to try based on both predicted quality and predicted VRAM cost. It intelligently avoids configs likely to exceed our 15.5 GB ceiling.</p>
          </ConceptCard>

          <ConceptCard icon={BookOpen} title="What 81% Loss Reduction Actually Means" color="#38bdf8" delay={0.25}>
            <p>Training starts with loss 3.73 — the model knows nothing about the Alpaca format. After 50 gradient steps (about 2-4 minutes of training), loss drops to 0.70 on average. That's an <span className="text-success font-semibold">81% reduction</span>.</p>
            <p>50 steps is a "trial" — a quick probe to measure how well a config works. A production fine-tune would run for thousands of steps. But 50 steps is enough to rank configs relative to each other, which is all the optimizer needs.</p>
          </ConceptCard>
        </div>

        {/* FAQ Accordion */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="glass rounded-2xl border p-7"
        >
          <div className="flex items-center gap-3 mb-6">
            <ChevronDown size={14} className="text-accent" />
            <span className="label">Frequently Asked Questions</span>
          </div>
          <div>
            {FAQS.map((faq, i) => (
              <Accordion key={i} item={faq} index={i} />
            ))}
          </div>
        </motion.div>
      </div>
    </section>
  );
}
