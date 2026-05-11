import { useEffect, useRef } from 'react';
import { motion } from 'framer-motion';
import { Terminal } from 'lucide-react';

interface Props { lines: string[]; running: boolean }

export default function LogTerminal({ lines, running }: Props) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [lines.length]);

  return (
    <section className="py-16 border-t border-white/5">
      <div className="max-w-7xl mx-auto px-6">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="glass rounded-2xl border overflow-hidden"
        >
          {/* Terminal header */}
          <div className="flex items-center gap-3 px-5 py-3 border-b border-white/5 bg-white/2">
            <div className="flex gap-1.5">
              <div className="w-2.5 h-2.5 rounded-full bg-danger/60" />
              <div className="w-2.5 h-2.5 rounded-full bg-warning/60" />
              <div className="w-2.5 h-2.5 rounded-full bg-success/60" />
            </div>
            <div className="flex items-center gap-2 ml-2">
              <Terminal size={12} className="text-[#444]" />
              <span className="font-mono text-[10px] text-[#444]">
                run_optimization.py — optimizer stdout
              </span>
            </div>
            {running && (
              <div className="ml-auto flex items-center gap-1.5">
                <div className="w-1.5 h-1.5 rounded-full bg-success animate-pulse" />
                <span className="font-mono text-[9px] text-success">LIVE</span>
              </div>
            )}
          </div>

          {/* Log output */}
          <div className="h-48 overflow-y-auto terminal-scroll bg-[#020202] p-4">
            {lines.length === 0 ? (
              <div className="text-[#333] font-mono text-[11px]">
                {'> '} awaiting training output...
              </div>
            ) : (
              lines.map((line, i) => {
                const isInfo  = line.includes('INFO');
                const isWarn  = line.includes('WARNING') || line.includes('WARN');
                const isErr   = line.includes('ERROR') || line.includes('FAIL');
                const isDone  = line.includes('COMPLETE') || line.includes('DONE');
                const color = isErr ? '#f87171' : isWarn ? '#fb923c' : isDone ? '#34d399' : isInfo ? '#38bdf8' : '#555';

                return (
                  <motion.div
                    key={i}
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    className="font-mono text-[10px] leading-5 whitespace-pre-wrap break-all"
                    style={{ color }}
                  >
                    {line}
                  </motion.div>
                );
              })
            )}
            <div ref={bottomRef} />
          </div>
        </motion.div>
      </div>
    </section>
  );
}
