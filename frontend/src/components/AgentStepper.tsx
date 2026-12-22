import { useState } from "react";
import { CheckCircle2, ChevronDown, ChevronRight, RotateCcw, AlertTriangle } from "lucide-react";
import type { AgentTraceStep } from "../types";

export function AgentStepper({ steps, retryCount }: { steps: AgentTraceStep[]; retryCount: number }) {
  const [expandedIdx, setExpandedIdx] = useState<number | null>(null);

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="flex items-center justify-between mb-3">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          4-Agent LangGraph Pipeline
        </h3>
        {retryCount > 0 && (
          <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/15 border border-amber-500/30 px-2.5 py-0.5 text-[11px] font-medium text-amber-300">
            <RotateCcw className="w-3 h-3" />
            Self-Correction Retries: {retryCount}
          </span>
        )}
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        {steps.map((step, idx) => {
          const isOpen = expandedIdx === idx;
          const badgeColor =
            step.status === "completed"
              ? "text-emerald-400"
              : step.status === "retrying"
              ? "text-amber-400"
              : "text-rose-400";

          return (
            <div
              key={`${step.agent_name}-${idx}`}
              className="rounded-lg border border-slate-800 bg-slate-950/70 p-3"
            >
              <button
                type="button"
                onClick={() => setExpandedIdx(isOpen ? null : idx)}
                className="w-full text-left flex items-start justify-between gap-2"
              >
                <div className="flex items-start gap-2 min-w-0">
                  {step.status === "completed" ? (
                    <CheckCircle2 className={`w-4 h-4 mt-0.5 shrink-0 ${badgeColor}`} />
                  ) : step.status === "retrying" ? (
                    <RotateCcw className={`w-4 h-4 mt-0.5 shrink-0 ${badgeColor}`} />
                  ) : (
                    <AlertTriangle className={`w-4 h-4 mt-0.5 shrink-0 ${badgeColor}`} />
                  )}
                  <div className="min-w-0">
                    <div className="text-xs font-semibold text-white flex items-center gap-2">
                      <span>{step.role}</span>
                      {step.attempt > 1 && (
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300">
                          Attempt {step.attempt}
                        </span>
                      )}
                    </div>
                    <p className="text-xs text-slate-400 mt-0.5 line-clamp-2">{step.summary}</p>
                  </div>
                </div>
                <div className="flex items-center gap-1.5 shrink-0 text-[11px] text-slate-500 font-mono">
                  <span>{step.duration_ms.toFixed(1)}ms</span>
                  {isOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                </div>
              </button>

              {isOpen && (
                <pre className="mt-2.5 max-h-48 overflow-auto rounded bg-slate-900 p-2 text-[11px] text-slate-300 font-mono border border-slate-800">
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
