import './index.css';
import { useOptimizationData } from './hooks/useData';
import { useBenchmarks }       from './hooks/useBenchmarks';
import Nav               from './components/Nav';
import Hero              from './components/Hero';
import StatusBar         from './components/StatusBar';
import ExplainerSection  from './components/ExplainerSection';
import ParetoSection     from './components/ParetoSection';
import TrialGrid         from './components/TrialGrid';
import BenchmarksSection from './components/BenchmarksSection';
import ConclusionSection from './components/ConclusionSection';
import ArchSection       from './components/ArchSection';
import HardwareSection   from './components/HardwareSection';
import LogTerminal       from './components/LogTerminal';
import ResearchSection   from './components/ResearchSection';
import Footer            from './components/Footer';

export default function App() {
  const {
    status, trials, pareto, vram, logLines,
    apiOnline, runOptimization, stopOptimization,
  } = useOptimizationData(3000);

  const { data: benchmarks, curves } = useBenchmarks();

  return (
    <div className="min-h-screen bg-[#030303] text-white">
      <Nav
        status={status}
        apiOnline={apiOnline}
        onRun={() => runOptimization(30)}
        onStop={stopOptimization}
      />

      <main>
        <Hero          status={status} />
        <StatusBar     status={status} />
        <ExplainerSection />
        <ParetoSection trials={trials} pareto={pareto} vram={vram} />
        <LogTerminal   lines={logLines} running={status.running} />
        <TrialGrid
          trials={trials}
          trialSummaries={benchmarks.trial_summaries}
          bestCurve={benchmarks.best_curve}
        />
        <BenchmarksSection data={benchmarks} curves={curves} />
        <ConclusionSection />
        <ArchSection />
        <HardwareSection   gpu={status.gpu} />
        <ResearchSection />
      </main>

      <Footer />
    </div>
  );
}
