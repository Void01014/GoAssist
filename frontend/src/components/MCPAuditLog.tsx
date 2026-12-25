import { Check, Terminal, X } from "lucide-react";
import type { ToolCallRecord } from "../types";

export function MCPAuditLog({ calls }: { calls: ToolCallRecord[] }) {
  return (
    <div className="rounded-xl border border-neutral-800 bg-[#111111] p-4">
      <div className="flex items-center gap-2 mb-3">
        <Terminal className="w-3.5 h-3.5 text-neutral-400" />
        <h3 className="font-mono text-[11px] font-semibold uppercase tracking-[0.14em] text-neutral-400">
          tool calls ({calls.length})
        </h3>
      </div>
      <div className="space-y-1.5 max-h-56 overflow-y-auto pr-1">
        {calls.map((call, idx) => (
          <div
            key={`${call.tool_name}-${idx}`}
            className="flex items-center justify-between gap-2 rounded-lg border border-neutral-800 bg-[#080808] px-3 py-1.5 font-mono text-[11px]"
          >
            <div className="flex items-center gap-2 min-w-0">
              {call.success ? (
                <span className="inline-flex items-center gap-0.5 text-white shrink-0">
                  <Check className="w-3 h-3" />
                  [OK]
                </span>
              ) : (
                <span className="inline-flex items-center gap-0.5 text-neutral-400 shrink-0">
                  <X className="w-3 h-3" />
                  [ERR]
                </span>
              )}
              <span className="text-neutral-100 shrink-0">{call.tool_name}</span>
              <span className="text-neutral-500 truncate">{call.summary || call.error}</span>
            </div>
            <span className="text-[10px] text-neutral-600 shrink-0">
              {call.duration_ms.toFixed(1)}ms
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
