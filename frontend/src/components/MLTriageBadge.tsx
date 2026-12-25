import { Cpu } from "lucide-react";
import type { MLPrediction } from "../types";

export function MLTriageBadge({ prediction }: { prediction: MLPrediction }) {
  const pct = Math.round(prediction.confidence * 100);
  const complexityStyle =
    prediction.complexity === "high"
      ? "bg-white text-black border-white"
      : prediction.complexity === "medium"
      ? "bg-neutral-900 text-neutral-100 border-neutral-500"
      : "bg-transparent text-neutral-400 border-neutral-700";

  return (
    <div className="rounded-xl border border-neutral-800 bg-[#111111] p-4 flex flex-wrap items-center gap-4">
      <div className="flex items-center gap-2.5">
        <div className="h-8 w-8 rounded-lg bg-[#080808] border border-neutral-700 flex items-center justify-center text-white">
          <Cpu className="w-4 h-4" />
        </div>
        <div>
          <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-neutral-500">
            triage
          </div>
          <div className="text-sm font-semibold text-white font-mono">{prediction.intent}</div>
        </div>
      </div>

      <div className="flex-1 min-w-[140px]">
        <div className="flex justify-between font-mono text-[11px] text-neutral-500 mb-1.5">
          <span>confidence ({prediction.model_name})</span>
          <span className="text-white font-medium">{pct}%</span>
        </div>
        <div className="h-1 w-full rounded-full bg-neutral-800 overflow-hidden">
          <div className="h-full bg-white rounded-full transition-all" style={{ width: `${pct}%` }} />
        </div>
      </div>

      <span className={`px-2.5 py-0.5 rounded-full border font-mono text-[11px] ${complexityStyle}`}>
        {prediction.complexity}
      </span>
      <span className="text-xs font-mono text-neutral-500">
        {prediction.inference_time_ms.toFixed(2)}ms
      </span>
    </div>
  );
}
