export interface Trial {
  trial_id:     number;
  rank:         number;
  alpha:        number;
  dropout:      number;
  modules:      string[];
  perplexity:   number;
  peak_vram_gb: number;
  aborted:      boolean;
  checkpoint:   string;
  is_pareto?:   boolean;
}

export interface ParetoPoint {
  trial_id:       number;
  rank:           number;
  alpha:          number;
  dropout:        number;
  target_modules: string[];
  perplexity:     number;
  vram_gb:        number;
}

export interface GPUInfo {
  name:            string;
  vram_used_gb:    number;
  vram_total_gb:   number;
  vram_free_gb:    number;
  utilization_pct: number;
  temperature_c:   number;
}

export interface OptimizationStatus {
  running:           boolean;
  pid:               number | null;
  total_trials:      number;
  completed_trials:  number;
  best_perplexity:   number | null;
  pareto_size:       number;
  gpu:               GPUInfo;
}

export interface VRAMSample {
  ts:       string;
  vram:     number;
  trial_id: number;
}
