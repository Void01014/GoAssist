import { useState } from "react";
import { AlertTriangle, CheckCircle2, ChevronDown, ChevronRight, RotateCcw } from "lucide-react";
import type { AgentTraceStep } from "../types";

export function AgentStepper({ steps, retryCount }: { steps: AgentTraceStep[]; retryCount: number }) {
  const [expandedIdx, setExpandedIdx] = useState<number | null>(null);

  return (
    <div className="rounded-xl border border-neutral-800 bg-[#111111] p-4">
      <div className="flex items-center justify-between mb-3">
        <h3 className="font-mono text-[11px] font-semibold uppercase tracking-[0.14em] text-neutral-400">
          agent trace
        </h3>
        {retryCount > 0 && (
          <span className="inline-flex items-center gap-1 rounded-full border border-dashed border-neutral-500 bg-[#080808] px-2.5 py-0.5 font-mono text-[10px] text-neutral-200">
            <RotateCcw className="w-3 h-3" />
            retries: {retryCount}
          </span>
        )}
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        {steps.map((step, idx) => {
          const isOpen = expandedIdx === idx;
          const iconClass =
            step.status === "completed"
              ? "text-white"
              : step.status === "retrying"
              ? "text-neutral-300"
              : "text-neutral-500";

          return (
            <div
              key={`${step.agent_name}-${idx}`}
              className="rounded-lg border border-neutral-800 bg-[#0a0a0a] p-3 hover:border-neutral-700 transition"
            >
              <button
                type="button"
                onClick={() => setExpandedIdx(isOpen ? null : idx)}
                className="w-full text-left flex items-start justify-between gap-2"
              >
                <div className="flex items-start gap-2 min-w-0">
                  {step.status === "completed" ? (
                    <CheckCircle2 className={`w-4 h-4 mt-0.5 shrink-0 ${iconClass}`} />
                  ) : step.status === "retrying" ? (
                    <RotateCcw className={`w-4 h-4 mt-0.5 shrink-0 ${iconClass}`} />
                  ) : (
                    <AlertTriangle className={`w-4 h-4 mt-0.5 shrink-0 ${iconClass}`} />
                  )}
                  <div className="min-w-0">
                    <div className="font-mono text-xs font-semibold text-white flex items-center gap-2">
                      <span>{step.role}</span>
                      {step.attempt > 1 && (
                        <span className="text-[10px] px-1.5 py-0.5 rounded border border-neutral-700 text-neutral-300">
                          #{step.attempt}
                        </span>
                      )}
                    </div>
                    <p className="text-xs text-neutral-400 mt-0.5 line-clamp-2">{step.summary}</p>
                  </div>
                </div>
                <div className="flex items-center gap-1.5 shrink-0 text-[11px] text-neutral-500 font-mono">
                  <span>{step.duration_ms.toFixed(1)}ms</span>
                  {isOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                </div>
              </button>

              {isOpen && (
                <pre className="mt-2.5 max-h-48 overflow-auto rounded bg-[#080808] p-2.5 text-[11px] text-neutral-300 font-mono border border-neutral-800">
                  {JSON.stringify(step.output_payload, null, 2)}
                </pre>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
