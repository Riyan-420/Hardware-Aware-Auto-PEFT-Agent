import { useEffect, useRef, useState } from 'react';
import type { OptimizationStatus, ParetoPoint, Trial, VRAMSample } from '../types';

const API = '';   // proxied through Vite → localhost:8000

const DEFAULT_STATUS: OptimizationStatus = {
  running: false,
  pid: null,
  total_trials: 30,
  completed_trials: 0,
  best_perplexity: null,
  pareto_size: 0,
  gpu: {
    name: 'RTX 5080 Laptop GPU',
    vram_used_gb: 0,
    vram_total_gb: 17.1,
    vram_free_gb: 17.1,
    utilization_pct: 0,
    temperature_c: 0,
  },
};

async function fetchJSON<T>(url: string, fallback: T): Promise<T> {
  try {
    const res = await fetch(url);
    if (!res.ok) return fallback;
    return await res.json() as T;
  } catch {
    return fallback;
  }
}

export function useOptimizationData(pollMs = 3000) {
  const [status, setStatus]   = useState<OptimizationStatus>(DEFAULT_STATUS);
  const [trials, setTrials]   = useState<Trial[]>([]);
  const [pareto, setPareto]   = useState<ParetoPoint[]>([]);
  const [vram, setVram]       = useState<VRAMSample[]>([]);
  const [logLines, setLog]    = useState<string[]>([]);
  const [apiOnline, setOnline]= useState(false);

  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);

  async function refresh() {
    const [s, t, p, v, l] = await Promise.all([
      fetchJSON<OptimizationStatus>(`${API}/api/status`, DEFAULT_STATUS),
      fetchJSON<Trial[]>(`${API}/api/trials`, []),
      fetchJSON<ParetoPoint[]>(`${API}/api/pareto`, []),
      fetchJSON<VRAMSample[]>(`${API}/api/vram/history?n=120`, []),
      fetchJSON<{ lines: string[] }>(`${API}/api/log?lines=30`, { lines: [] }),
    ]);
    setStatus(s);
    setTrials(t);
    setPareto(p);
    setVram(v);
    setLog(l.lines);
    setOnline(true);
  }

  useEffect(() => {
    refresh();
    intervalRef.current = setInterval(refresh, pollMs);
    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current);
    };
  }, [pollMs]);

  async function runOptimization(trials = 30) {
    try {
      await fetch(`${API}/api/run?trials=${trials}`, { method: 'POST' });
      setTimeout(refresh, 800);
    } catch { /* api not ready */ }
  }

  async function stopOptimization() {
    try {
      await fetch(`${API}/api/stop`, { method: 'POST' });
      setTimeout(refresh, 800);
    } catch { /* noop */ }
  }

  return { status, trials, pareto, vram, logLines, apiOnline, runOptimization, stopOptimization, refresh };
}
