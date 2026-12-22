import { Cpu } from "lucide-react";
import type { MLPrediction } from "../types";

export function MLTriageBadge({ prediction }: { prediction: MLPrediction }) {
  const pct = Math.round(prediction.confidence * 100);
  const complexityColor =
    prediction.complexity === "high"
      ? "text-rose-300 bg-rose-500/15 border-rose-500/30"
      : prediction.complexity === "medium"
      ? "text-amber-300 bg-amber-500/15 border-amber-500/30"
      : "text-emerald-300 bg-emerald-500/15 border-emerald-500/30";

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 flex flex-wrap items-center gap-4">
      <div className="flex items-center gap-2.5">
        <div className="h-8 w-8 rounded-lg bg-violet-500/15 border border-violet-500/30 flex items-center justify-center text-violet-300">
          <Cpu className="w-4 h-4" />
        </div>
        <div>
          <div className="text-[11px] uppercase tracking-wider text-slate-400">ML Triage</div>
          <div className="text-sm font-semibold text-white font-mono">{prediction.intent}</div>
        </div>
      </div>

      <div className="flex-1 min-w-[140px]">
        <div className="flex justify-between text-[11px] text-slate-400 mb-1">
          <span>Confidence ({prediction.model_name})</span>
          <span className="text-slate-200 font-medium">{pct}%</span>
        </div>
        <div className="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
          <div className="h-full bg-sky-500 rounded-full" style={{ width: `${pct}%` }} />
        </div>
      </div>

      <span className={`px-2.5 py-1 rounded-full border text-xs font-medium ${complexityColor}`}>
        complexity: {prediction.complexity}
      </span>
      <span className="text-xs font-mono text-slate-400">
        {prediction.inference_time_ms.toFixed(2)} ms
      </span>
    </div>
  );
}
