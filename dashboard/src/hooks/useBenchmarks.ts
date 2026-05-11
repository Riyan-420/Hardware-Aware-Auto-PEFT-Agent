import { useEffect, useState } from 'react';

export interface PEFTComparison {
  method:              string;
  trainable_pct:       number;
  trainable_params_m:  number;
  vram_gb:             number;
  possible:            boolean;
  adapter_mb:          number;
  source:              string;
  highlight?:          boolean;
}

export interface KeyFinding {
  metric:   string;
  value:    string;
  subvalue: string;
  delta:    string;
  color:    string;
}

export interface TrialSummary {
  trial_id:       number;
  n_steps:        number;
  init_loss:      number;
  final_loss:     number;
  min_loss:       number;
  reduction:      number;
  rank:           number;
  alpha:          number;
  modules:        string[];
  trainable_pct:  number;
}

export interface BestCurve {
  trial_id:   number;
  steps:      number[];
  loss_curve: number[];
  rank:       number;
  alpha:      number;
}

export interface Benchmarks {
  generated_at:        string;
  n_trials_analyzed:   number;
  n_trials_50step:     number;
  peft_comparison:     PEFTComparison[];
  key_findings:        KeyFinding[];
  trial_summaries:     TrialSummary[];
  best_curve:          BestCurve;
  aggregate: {
    avg_init_loss:         number;
    avg_final_loss:        number;
    avg_min_loss:          number;
    avg_loss_reduction:    number;
    trainable_params:      number;
    total_params:          number;
    trainable_pct:         number;
    adapter_mb:            number;
    model_gb:              number;
    storage_reduction_pct: number;
  };
}

export interface LossCurve {
  trial_id: number;
  n_steps:  number;
  curve:    { step: number; loss: number }[];
  rank:     number;
  alpha:    number;
}

const EMPTY: Benchmarks = {
  generated_at: '', n_trials_analyzed: 0, n_trials_50step: 0,
  peft_comparison: [], key_findings: [], trial_summaries: [], 
  best_curve: { trial_id: 0, steps: [], loss_curve: [], rank: 128, alpha: 512 },
  aggregate: {
    avg_init_loss: 0, avg_final_loss: 0, avg_min_loss: 0, avg_loss_reduction: 0,
    trainable_params: 0, total_params: 0, trainable_pct: 0,
    adapter_mb: 0, model_gb: 0, storage_reduction_pct: 0,
  },
};

async function fetchJSON<T>(url: string, fallback: T): Promise<T> {
  try {
    const r = await fetch(url);
    if (!r.ok) return fallback;
    return await r.json() as T;
  } catch { return fallback; }
}

export function useBenchmarks() {
  const [data, setData]     = useState<Benchmarks>(EMPTY);
  const [curves, setCurves] = useState<LossCurve[]>([]);
  const [loaded, setLoaded] = useState(false);

  async function load() {
    const [b, c] = await Promise.all([
      fetchJSON<Benchmarks>('/api/benchmarks', EMPTY),
      fetchJSON<LossCurve[]>('/api/losshistory', []),
    ]);
    setData(b);
    setCurves(c);
    setLoaded(true);
  }

  useEffect(() => {
    load();
    const id = setInterval(load, 15000);   // refresh every 15s
    return () => clearInterval(id);
  }, []);

  return { data, curves, loaded };
}
